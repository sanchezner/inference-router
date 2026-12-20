package e2e_test

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/sanchezner/inference-router/internal/clock"
	"github.com/sanchezner/inference-router/internal/contract"
	"github.com/sanchezner/inference-router/internal/mockworker"
	"github.com/sanchezner/inference-router/internal/router"
)

type mockProc struct {
	t      *testing.T
	w      *mockworker.Worker
	clk    *clock.Fake
	srv    *httptest.Server
	ctx    context.Context
	cancel context.CancelFunc
	done   chan error
	wg     sync.WaitGroup
}

func startMock(t *testing.T, cfg mockworker.Config, wrap func(http.Handler) http.Handler) *mockProc {
	t.Helper()
	clk := clock.NewFake(time.Unix(1_700_000_000, 0))
	w, err := mockworker.New(cfg, clk)
	if err != nil {
		t.Fatal(err)
	}
	h := w.Handler()
	if wrap != nil {
		h = wrap(h)
	}
	ctx, cancel := context.WithCancel(context.Background())
	m := &mockProc{
		t:      t,
		w:      w,
		clk:    clk,
		srv:    httptest.NewServer(h),
		ctx:    ctx,
		cancel: cancel,
		done:   make(chan error, 1),
	}
	go func() { m.done <- w.Run(ctx) }()
	t.Cleanup(m.stop)
	return m
}

func (m *mockProc) stop() {
	m.cancel()
	select {
	case <-m.done:
	case <-time.After(5 * time.Second):
		m.t.Error("mock loop did not stop")
	}
	m.wg.Wait()
	m.srv.CloseClientConnections()
	m.srv.Close()
}

func (m *mockProc) drive() {
	m.wg.Add(1)
	go func() {
		defer m.wg.Done()
		for m.clk.BlockUntil(m.ctx, 1) == nil {
			m.clk.Advance(time.Hour)
		}
	}()
}

func (m *mockProc) step() {
	m.t.Helper()
	ctx, cancel := context.WithTimeout(m.ctx, 5*time.Second)
	defer cancel()
	if err := m.clk.BlockUntil(ctx, 1); err != nil {
		m.t.Fatal(err)
	}
	m.clk.Advance(time.Hour)
}

func (m *mockProc) kill() {
	m.srv.CloseClientConnections()
	m.srv.Close()
}

func mockConfig() mockworker.Config {
	cfg := mockworker.DefaultConfig()
	cfg.Seed = 1
	cfg.PrefillPerUncachedToken = time.Millisecond
	cfg.DecodeBase = time.Millisecond
	cfg.DecodePerRunningSeq = 0
	return cfg
}

func routerConfig(t *testing.T, connect, ttfb, idle, shutdown time.Duration, urls ...string) router.Config {
	t.Helper()
	workers := make([]string, len(urls))
	for i, u := range urls {
		quoted, err := json.Marshal(u)
		if err != nil {
			t.Fatal(err)
		}
		workers[i] = fmt.Sprintf(`{"id":"w%d","url":%s}`, i, quoted)
	}
	if shutdown <= 0 {
		shutdown = 5 * time.Second
	}
	body := fmt.Sprintf(
		`{"workers":[%s],"timeouts":{"connect":%q,"time_to_first_byte":%q,"idle":%q},"health":{"interval":"1h","failures_to_eject":3,"successes_to_reinstate":2,"backoff":"5s"},"policy":"roundrobin","shutdown":%q}`,
		strings.Join(workers, ","), connect.String(), ttfb.String(), idle.String(), shutdown.String(),
	)
	cfg, err := router.Parse([]byte(body))
	if err != nil {
		t.Fatal(err)
	}
	return cfg
}

func startRouter(t *testing.T, cfg router.Config, clk clock.Clock) *httptest.Server {
	t.Helper()
	var (
		s   *router.Server
		err error
	)
	if clk == nil {
		s, err = router.New(cfg)
	} else {
		s, err = router.NewWithClock(cfg, clk)
	}
	if err != nil {
		t.Fatal(err)
	}
	rt := httptest.NewServer(s.Handler())
	t.Cleanup(rt.Close)
	return rt
}

func completionBody(t *testing.T, stream bool) string {
	t.Helper()
	b, err := json.Marshal(map[string]any{
		"model": "mock", "prompt": "hi", "max_tokens": 3, "stream": stream,
	})
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func postJSON(t *testing.T, url, body string) *http.Response {
	t.Helper()
	resp, err := http.Post(url, "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	return resp
}

func postAsync(t *testing.T, url, body string) <-chan *http.Response {
	t.Helper()
	got := make(chan *http.Response, 1)
	go func() {
		resp, err := http.Post(url, "application/json", strings.NewReader(body))
		if err != nil {
			t.Errorf("post: %v", err)
			return
		}
		got <- resp
	}()
	return got
}

func mustBody(t *testing.T, resp *http.Response) []byte {
	t.Helper()
	defer resp.Body.Close()
	b, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func parseEvents(t *testing.T, body []byte) []contract.Event {
	t.Helper()
	r := bufio.NewReader(bytes.NewReader(body))
	var out []contract.Event
	for {
		ev, err := contract.ReadEvent(context.Background(), r)
		if err == io.EOF {
			return out
		}
		if err != nil {
			t.Fatalf("event: %v body %s", err, body)
		}
		out = append(out, ev)
	}
}

func readEvents(ctx context.Context, body io.Reader) (<-chan contract.Event, <-chan error) {
	events := make(chan contract.Event)
	errs := make(chan error, 1)
	go func() {
		r := bufio.NewReader(body)
		for {
			ev, err := contract.ReadEvent(ctx, r)
			if err != nil {
				errs <- err
				return
			}
			events <- ev
		}
	}()
	return events, errs
}

func waitStats(t *testing.T, base string, ok func(contract.Stats) bool) contract.Stats {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	var last contract.Stats
	for {
		resp, err := http.Get(base + "/stats")
		if err != nil {
			t.Fatal(err)
		}
		body, err := io.ReadAll(resp.Body)
		resp.Body.Close()
		if err != nil {
			t.Fatal(err)
		}
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("/stats = %d %s", resp.StatusCode, body)
		}
		last, err = contract.ParseStats(body)
		if err != nil {
			t.Fatalf("/stats: %v body %s", err, body)
		}
		if ok(last) {
			return last
		}
		if time.Now().After(deadline) {
			t.Fatalf("stats never matched: %+v", last)
		}
		runtime.Gosched()
	}
}

func assertRouted(t *testing.T, resp *http.Response, workerID string) {
	t.Helper()
	if got := resp.Header.Get("X-Routed-To"); got != workerID {
		t.Fatalf("X-Routed-To = %q, want %q", got, workerID)
	}
	if got := resp.Header.Get("X-Routing-Reason"); got != router.PolicyRoundRobin {
		t.Fatalf("X-Routing-Reason = %q", got)
	}
}
