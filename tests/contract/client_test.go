package contract_test

import (
	"context"
	"errors"
	"io"
	"mime"
	"net/http"
	"net/http/httptest"
	"os"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/sanchezner/inference-router/internal/clock"
	"github.com/sanchezner/inference-router/internal/contract"
	"github.com/sanchezner/inference-router/internal/mockworker"
)

const requestTimeout = 30 * time.Second

// postHold watchdog, a hung worker fails the test instead of blocking the suite.
var errNoHeaders = errors.New("no response headers")

var epoch = time.Unix(1_700_000_000, 0)

// client talks to one worker
type client struct {
	base string
	http *http.Client
	live bool
}

type rig struct {
	client *client
	w      *mockworker.Worker
	clk    *clock.Fake
}

type arrival struct {
	resp   *http.Response
	cancel context.CancelFunc
}

func conformanceConfig() mockworker.Config {
	cfg := mockworker.DefaultConfig()
	cfg.BlockSize = 16
	cfg.BlocksTotal = 512
	cfg.CacheBlocks = 512
	cfg.MaxBatch = 4
	// small bc queue-full check has to see a 429 without having to open hundreds of connections
	cfg.QueueCap = 2
	cfg.PrefillPerUncachedToken = time.Millisecond
	cfg.DecodeBase = time.Millisecond
	cfg.DecodePerRunningSeq = time.Millisecond
	return cfg
}

func boot(t *testing.T, cfg mockworker.Config, clk *clock.Fake, advance bool) *rig {
	t.Helper()
	w, err := mockworker.New(cfg, clk)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	errc := make(chan error, 1)
	go func() { errc <- w.Run(ctx) }()
	var wg sync.WaitGroup
	if advance {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for clk.BlockUntil(ctx, 1) == nil {
				clk.Advance(time.Hour)
			}
		}()
	}
	srv := httptest.NewServer(w.Handler())
	t.Cleanup(func() {
		cancel()
		<-errc
		wg.Wait()
		srv.Close()
	})
	return &rig{
		client: &client{base: srv.URL, http: srv.Client()},
		w:      w,
		clk:    clk,
	}
}

func openPaced(t *testing.T) *client {
	t.Helper()
	if u := osGetenvWorker(); u != "" {
		return &client{base: u, http: &http.Client{}, live: true}
	}
	return boot(t, conformanceConfig(), clock.NewFake(epoch), true).client
}

func openStill(t *testing.T, paced *client) *client {
	t.Helper()
	if paced.live {
		return paced
	}
	return boot(t, conformanceConfig(), clock.NewFake(epoch), false).client
}

func osGetenvWorker() string {
	return strings.TrimRight(os.Getenv("WORKER_URL"), "/")
}

func (c *client) get(t *testing.T, path string) (int, http.Header, []byte) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), requestTimeout)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.base+path, nil)
	if err != nil {
		t.Fatal(err)
	}
	resp, err := c.http.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	b, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		t.Fatal(err)
	}
	return resp.StatusCode, resp.Header.Clone(), b
}

func (c *client) post(t *testing.T, ctx context.Context, body string) *http.Response {
	t.Helper()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.base+"/v1/completions", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := c.http.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	return resp
}

// waits for response headers and leaves body open, caller has to cancel to disco
func (c *client) postHold(body string) (*http.Response, context.CancelFunc, error) {
	ctx, cancel := context.WithCancel(context.Background())
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.base+"/v1/completions", strings.NewReader(body))
	if err != nil {
		cancel()
		return nil, nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	type result struct {
		resp *http.Response
		err  error
	}
	ch := make(chan result, 1)
	go func() {
		resp, err := c.http.Do(req)
		ch <- result{resp, err}
	}()
	timer := time.NewTimer(requestTimeout)
	defer timer.Stop()
	select {
	case res := <-ch:
		if res.err != nil {
			cancel()
			return nil, nil, res.err
		}
		return res.resp, cancel, nil
	case <-timer.C:
		cancel()
		<-ch
		return nil, nil, errNoHeaders
	}
}

func (c *client) stats(t *testing.T) contract.Stats {
	t.Helper()
	code, hdr, body := c.get(t, "/stats")
	if code != http.StatusOK {
		t.Fatalf("/stats = %d %s", code, body)
	}
	if got := mediaType(t, hdr); got != "application/json" {
		t.Fatalf("/stats Content-Type %s", got)
	}
	st, err := contract.ParseStats(body)
	if err != nil {
		t.Fatalf("/stats: %v body %s", err, body)
	}
	return st
}

func (c *client) waitStats(t *testing.T, ok func(contract.Stats) bool, why string) contract.Stats {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	var last contract.Stats
	for {
		last = c.stats(t)
		if ok(last) {
			return last
		}
		if time.Now().After(deadline) {
			t.Fatalf("%s: %+v", why, last)
		}
		runtime.Gosched()
	}
}

func (c *client) waitIdle(t *testing.T) contract.Stats {
	t.Helper()
	return c.waitStats(t, func(st contract.Stats) bool { return st.Idle() }, "worker never went idle")
}

func mediaType(t *testing.T, h http.Header) string {
	t.Helper()
	mt, _, err := mime.ParseMediaType(h.Get("Content-Type"))
	if err != nil {
		t.Fatalf("Content-Type %q: %v", h.Get("Content-Type"), err)
	}
	return mt
}

func release(held []arrival) {
	for i := range held {
		if held[i].cancel != nil {
			held[i].cancel()
			held[i].cancel = nil
		}
		if held[i].resp != nil && held[i].resp.Body != nil {
			held[i].resp.Body.Close()
			held[i].resp = nil
		}
	}
}
