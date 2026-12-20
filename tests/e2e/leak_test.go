package e2e_test

import (
	"context"
	"fmt"
	"io"
	"net"
	"net/http"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/sanchezner/inference-router/internal/clock"
	"github.com/sanchezner/inference-router/internal/contract"
	"github.com/sanchezner/inference-router/internal/mockworker"
	"github.com/sanchezner/inference-router/internal/router"
)

const leakStreams = 1000

func TestThousandConcurrentStreamsLeaveNoGoroutineLeak(t *testing.T) {
	worker := startLiveMock(t)
	rt := startLiveRouter(t, worker.base)

	client := &http.Client{Transport: &http.Transport{
		MaxIdleConns:        leakStreams,
		MaxIdleConnsPerHost: leakStreams,
		IdleConnTimeout:     30 * time.Second,
	}}
	defer client.CloseIdleConnections()

	body := completionBodyN(t, 4, true)
	warmup(t, client, rt.base, body)

	waitStats(t, worker.base, func(st contract.Stats) bool { return st.Idle() })
	before := goroutineBaseline()

	var failed atomic.Int64
	var wg sync.WaitGroup
	wg.Add(leakStreams)
	for range leakStreams {
		go func() {
			defer wg.Done()
			if err := readStream(client, rt.base, body); err != nil {
				failed.Add(1)
				t.Errorf("stream: %v", err)
			}
		}()
	}
	wg.Wait()
	if failed.Load() != 0 {
		t.Fatalf("%d of %d streams failed", failed.Load(), leakStreams)
	}

	waitStats(t, worker.base, func(st contract.Stats) bool { return st.Idle() })
	client.CloseIdleConnections()
	waitGoroutines(t, before, 32)
}

type liveProc struct {
	base string
}

func startLiveMock(t *testing.T) *liveProc {
	t.Helper()
	cfg := mockworker.DefaultConfig()
	cfg.Seed = 1
	cfg.PrefillPerUncachedToken = 50 * time.Microsecond
	cfg.DecodeBase = 50 * time.Microsecond
	cfg.DecodePerRunningSeq = 0
	cfg.MaxBatch = 128
	cfg.QueueCap = 2048
	cfg.BlocksTotal = 4096
	cfg.CacheBlocks = 4096

	w, err := mockworker.New(cfg, clock.System{})
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- w.Run(ctx) }()

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	srv := &http.Server{Handler: w.Handler(), ReadHeaderTimeout: 10 * time.Second}
	serveDone := make(chan error, 1)
	go func() { serveDone <- srv.Serve(ln) }()
	t.Cleanup(func() {
		shutdownHTTP(srv)
		cancel()
		select {
		case <-done:
		case <-time.After(5 * time.Second):
			t.Error("mock loop did not stop")
		}
		select {
		case <-serveDone:
		case <-time.After(5 * time.Second):
			t.Error("mock serve did not stop")
		}
	})
	return &liveProc{base: "http://" + ln.Addr().String()}
}

func startLiveRouter(t *testing.T, workerURL string) *liveProc {
	t.Helper()
	cfg := routerConfig(t, time.Second, 5*time.Second, 30*time.Second, 2*time.Second, workerURL)
	s, err := router.New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	s.Start()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	stop := make(chan struct{})
	serveDone := make(chan error, 1)
	go func() { serveDone <- router.Serve(ln, s.Handler(), cfg.Shutdown, stop) }()
	base := "http://" + ln.Addr().String()
	waitHealth(t, base)
	t.Cleanup(func() {
		close(stop)
		select {
		case err := <-serveDone:
			if err != nil {
				t.Errorf("router serve: %v", err)
			}
		case <-time.After(5 * time.Second):
			t.Error("router serve did not stop")
		}
		s.Close()
	})
	return &liveProc{base: base}
}

func completionBodyN(t *testing.T, maxTokens int, stream bool) string {
	t.Helper()
	return fmt.Sprintf(`{"model":"mock","prompt":"hi","max_tokens":%d,"stream":%t}`, maxTokens, stream)
}

func warmup(t *testing.T, client *http.Client, base, body string) {
	t.Helper()
	for range 8 {
		if err := readStream(client, base, body); err != nil {
			t.Fatal(err)
		}
	}
}

func readStream(client *http.Client, base, body string) error {
	resp, err := client.Post(base+"/v1/completions", "application/json", strings.NewReader(body))
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(resp.Body)
		return fmt.Errorf("status %d body %s", resp.StatusCode, b)
	}
	_, err = io.Copy(io.Discard, resp.Body)
	return err
}

func shutdownHTTP(srv *http.Server) {
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	_ = srv.Shutdown(ctx)
}

func goroutineBaseline() int {
	runtime.GC()
	time.Sleep(20 * time.Millisecond)
	runtime.GC()
	return runtime.NumGoroutine()
}

func waitGoroutines(t *testing.T, baseline, slack int) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	var last int
	for {
		runtime.GC()
		last = runtime.NumGoroutine()
		if last <= baseline+slack {
			return
		}
		if time.Now().After(deadline) {
			buf := make([]byte, 1<<16)
			buf = buf[:runtime.Stack(buf, true)]
			t.Fatalf("goroutines = %d, baseline %d + slack %d\n%s", last, baseline, slack, buf)
		}
		time.Sleep(20 * time.Millisecond)
	}
}
