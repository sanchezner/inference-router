package mockworker

import (
	"bufio"
	"context"
	"encoding/json"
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
)

type harness struct {
	t      *testing.T
	w      *Worker
	clk    *clock.Fake
	srv    *httptest.Server
	ctx    context.Context
	wg     sync.WaitGroup
	runErr chan error
}

func startWorker(t *testing.T, cfg Config) *harness {
	t.Helper()
	clk := clock.NewFake(epoch)
	w, err := New(cfg, clk)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	h := &harness{t: t, w: w, clk: clk, ctx: ctx, runErr: make(chan error, 1)}
	go func() { h.runErr <- w.Run(ctx) }()
	h.srv = httptest.NewServer(w.Handler())
	t.Cleanup(func() {
		cancel()
		<-h.runErr
		h.wg.Wait()
		h.srv.Close()
	})
	return h
}

// the loop has to be waiting on it first
func (h *harness) step() {
	h.t.Helper()
	if err := h.clk.BlockUntil(h.ctx, 1); err != nil {
		h.t.Fatal(err)
	}
	h.clk.Advance(time.Hour)
}

func (h *harness) autoAdvance() {
	h.wg.Add(1)
	go func() {
		defer h.wg.Done()
		for h.clk.BlockUntil(h.ctx, 1) == nil {
			h.clk.Advance(time.Hour)
		}
	}()
}

func (h *harness) post(ctx context.Context, body string) *http.Response {
	h.t.Helper()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, h.srv.URL+"/v1/completions", strings.NewReader(body))
	if err != nil {
		h.t.Fatal(err)
	}
	resp, err := h.srv.Client().Do(req)
	if err != nil {
		h.t.Fatal(err)
	}
	return resp
}

func (h *harness) get(path string) (int, []byte) {
	h.t.Helper()
	resp, err := h.srv.Client().Get(h.srv.URL + path)
	if err != nil {
		h.t.Fatal(err)
	}
	defer resp.Body.Close()
	b, err := io.ReadAll(resp.Body)
	if err != nil {
		h.t.Fatal(err)
	}
	return resp.StatusCode, b
}

func (h *harness) stats() contract.Stats {
	h.t.Helper()
	code, b := h.get("/stats")
	if code != http.StatusOK {
		h.t.Fatalf("/stats = %d", code)
	}
	st, err := contract.ParseStats(b)
	if err != nil {
		h.t.Fatalf("/stats breaks the contract: %v", err)
	}
	return st
}

func (h *harness) waitIdle() contract.Stats {
	h.t.Helper()
	deadline := time.Now().Add(10 * time.Second)
	for {
		st := h.stats()
		if st.Idle() {
			return st
		}
		if time.Now().After(deadline) {
			h.t.Fatalf("worker never went idle: %+v", st)
		}
		runtime.Gosched()
	}
}

func completion(prompt string, maxTokens int, stream bool) string {
	b, _ := json.Marshal(map[string]any{"model": "mock", "prompt": prompt, "max_tokens": maxTokens, "stream": stream})
	return string(b)
}

func expectHTTPError(t *testing.T, resp *http.Response, status int) contract.HTTPError {
	t.Helper()
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != status {
		t.Fatalf("status %d body %s, want %d", resp.StatusCode, b, status)
	}
	e, err := contract.ParseHTTPError(resp.StatusCode, b, resp.Header.Get("Retry-After"))
	if err != nil {
		t.Fatalf("error response breaks the contract: %v", err)
	}
	return e
}

func TestStreamingEventSequence(t *testing.T) {
	h := startWorker(t, smallConfig())
	h.autoAdvance()
	resp := h.post(context.Background(), completion("hello", 5, true))
	defer resp.Body.Close()
	if ct := resp.Header.Get("Content-Type"); ct != "text/event-stream" {
		t.Fatalf("Content-Type = %q", ct)
	}
	r := bufio.NewReader(resp.Body)
	for i := range 5 {
		ev, err := contract.ReadEvent(context.Background(), r)
		if err != nil {
			t.Fatalf("event %d: %v", i, err)
		}
		if ev.Kind != contract.KindChunk || ev.Chunk.IsFinal() != (i == 4) {
			t.Fatalf("event %d = %+v", i, ev)
		}
	}
	ev, err := contract.ReadEvent(context.Background(), r)
	if err != nil || ev.Kind != contract.KindDone {
		t.Fatalf("after the final chunk: %+v %v, want [DONE]", ev, err)
	}
	if _, err := contract.ReadEvent(context.Background(), r); err != io.EOF {
		t.Fatalf("after [DONE]: %v, want EOF", err)
	}
}

func TestNonStreamingBody(t *testing.T) {
	h := startWorker(t, smallConfig())
	h.autoAdvance()
	resp := h.post(context.Background(), completion("hello", 5, false))
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	c, err := contract.ParseFinalChunk(b)
	if err != nil {
		t.Fatalf("body %s breaks the contract: %v", b, err)
	}
	if len(c.Text) != 5*4 || c.Usage.CompletionTokens != 5 || c.Usage.PromptTokens != 2 {
		t.Fatalf("got %+v usage %+v", c, *c.Usage)
	}
}

func TestBadRequestsGet400And413(t *testing.T) {
	h := startWorker(t, smallConfig())
	expectHTTPError(t, h.post(context.Background(), `{"model":`), http.StatusBadRequest)
	expectHTTPError(t, h.post(context.Background(), `{"model":"other","prompt":"x","max_tokens":1}`), http.StatusBadRequest)
	expectHTTPError(t, h.post(context.Background(), completion("x", 10_000, true)), http.StatusRequestEntityTooLarge)
}

func TestFullQueueGets429(t *testing.T) {
	cfg := smallConfig()
	cfg.MaxBatch = 1
	cfg.QueueCap = 1
	h := startWorker(t, cfg)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	running := h.post(ctx, completion("a", 4, true))
	defer running.Body.Close()
	waiting := h.post(ctx, completion("b", 4, true))
	defer waiting.Body.Close()

	e := expectHTTPError(t, h.post(context.Background(), completion("c", 4, true)), http.StatusTooManyRequests)
	if e.RetryAfter < 1 {
		t.Fatalf("Retry-After = %d", e.RetryAfter)
	}
	if st := h.stats(); st.RequestsRunning != 1 || st.RequestsWaiting != 1 || st.Counters.RequestsRejected != 1 {
		t.Fatalf("stats = %+v", st)
	}
}

func TestCancelledStreamsReturnTheirBlocks(t *testing.T) {
	cfg := smallConfig()
	cfg.BlockSize = 16
	cfg.BlocksTotal = 8192
	cfg.MaxBatch = 32
	cfg.QueueCap = 64
	h := startWorker(t, cfg)
	h.autoAdvance()

	var wg sync.WaitGroup
	errs := make(chan string, 20)
	for i := range 20 {
		cancelled := i%4 == 0
		wg.Add(1)
		go func() {
			defer wg.Done()
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			maxTokens := 8
			if cancelled {
				// long enough that it cant finish before canceling
				maxTokens = 20_000
			}
			resp := h.post(ctx, completion("shared prompt", maxTokens, true))
			defer resp.Body.Close()
			r := bufio.NewReader(resp.Body)
			for {
				ev, err := contract.ReadEvent(ctx, r)
				if err != nil {
					errs <- err.Error()
					return
				}
				if cancelled {
					cancel()
					return
				}
				if ev.Kind == contract.KindDone {
					return
				}
			}
		}()
	}
	wg.Wait()
	close(errs)
	for e := range errs {
		t.Errorf("stream: %s", e)
	}

	st := h.waitIdle()
	if st.BlocksFree != st.BlocksTotal || st.Counters.RequestsFinished != 15 || st.Counters.RequestsAborted != 5 {
		t.Fatalf("after cancels: %+v", st)
	}
}

func TestDieAfterDropsConnections(t *testing.T) {
	cfg := smallConfig()
	cfg.DieAfter = 3
	h := startWorker(t, cfg)
	h.autoAdvance()
	resp := h.post(context.Background(), completion("x", 10, true))
	defer resp.Body.Close()
	r := bufio.NewReader(resp.Body)
	chunks := 0
	for {
		ev, err := contract.ReadEvent(context.Background(), r)
		if err != nil {
			break
		}
		if ev.Kind == contract.KindDone {
			t.Fatal("stream finished cleanly on a dead worker")
		}
		if ev.Kind == contract.KindChunk {
			chunks++
		}
	}
	if chunks != 3 {
		t.Fatalf("chunks before death = %d, want 3", chunks)
	}
	<-h.w.Dead()
	if _, err := h.srv.Client().Get(h.srv.URL + "/health"); err == nil {
		t.Fatal("/health answered on a dead worker")
	}
}

func TestReject429LeavesHealthOK(t *testing.T) {
	cfg := smallConfig()
	cfg.Reject429 = true
	h := startWorker(t, cfg)
	e := expectHTTPError(t, h.post(context.Background(), completion("x", 1, true)), http.StatusTooManyRequests)
	if e.Info.Type != contract.TypeQueueFull || e.RetryAfter < 1 {
		t.Fatalf("429 = %+v", e)
	}
	if code, b := h.get("/health"); code != http.StatusOK {
		t.Fatalf("/health = %d %s", code, b)
	}
	if st := h.stats(); !st.Idle() {
		t.Fatalf("rejected request occupied the worker: %+v", st)
	}
}

func TestHangWritesNothing(t *testing.T) {
	cfg := smallConfig()
	cfg.Hang = true
	w, err := New(cfg, clock.NewFake(epoch))
	if err != nil {
		t.Fatal(err)
	}
	for _, path := range []string{"/health", "/stats", "/v1/completions"} {
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		req := httptest.NewRequestWithContext(ctx, http.MethodGet, path, nil)
		rec := httptest.NewRecorder()
		w.Handler().ServeHTTP(rec, req)
		if rec.Body.Len() != 0 || len(rec.Header()) != 0 || rec.Flushed {
			t.Fatalf("%s wrote %q with headers %v", path, rec.Body.String(), rec.Header())
		}
	}
}

func TestStartupDelayReportsStarting(t *testing.T) {
	cfg := smallConfig()
	cfg.StartupDelay = 10 * time.Second
	h := startWorker(t, cfg)

	code, b := h.get("/health")
	if hl, err := contract.ParseHealth(b); err != nil || hl.Status != contract.HealthStarting || code != http.StatusServiceUnavailable {
		t.Fatalf("/health = %d %s", code, b)
	}
	expectHTTPError(t, h.post(context.Background(), completion("x", 1, true)), http.StatusServiceUnavailable)

	h.clk.Advance(10 * time.Second)
	if code, b := h.get("/health"); code != http.StatusOK {
		t.Fatalf("/health after startup = %d %s", code, b)
	}
}

func TestDrainFinishesInFlightAndRefusesNew(t *testing.T) {
	h := startWorker(t, smallConfig())
	resp := h.post(context.Background(), completion("x", 3, true))
	defer resp.Body.Close()

	if err := h.w.Drain(context.Background()); err != nil {
		t.Fatal(err)
	}
	if code, b := h.get("/health"); code != http.StatusServiceUnavailable || !strings.Contains(string(b), contract.HealthDraining) {
		t.Fatalf("/health while draining = %d %s", code, b)
	}
	expectHTTPError(t, h.post(context.Background(), completion("y", 1, true)), http.StatusServiceUnavailable)
	select {
	case <-h.w.Drained():
		t.Fatal("drained with a request in flight")
	default:
	}

	for range 3 {
		h.step()
	}
	b, _ := io.ReadAll(resp.Body)
	if !strings.HasSuffix(string(b), string(contract.DoneSSE())) {
		t.Fatalf("in-flight stream did not finish: %q", b)
	}
	<-h.w.Drained()
}
