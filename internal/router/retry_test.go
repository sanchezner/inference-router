package router

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	"github.com/sanchezner/inference-router/internal/clock"
	"github.com/sanchezner/inference-router/internal/contract"
	"github.com/sanchezner/inference-router/internal/mockworker"
)

func TestRetryHidesADownWorker(t *testing.T) {
	live := startWorker(t, testWorkerConfig(), nil)
	live.drive()
	down := httptest.NewServer(http.NotFoundHandler())
	closed := down.URL
	down.Close()

	rt := httptest.NewServer(mustServer(t, configFor(t, closed, live.srv.URL)).Handler())
	t.Cleanup(rt.Close)

	resp := postJSON(t, rt.URL+"/v1/completions", completionBody(t, true))
	body := mustBody(t, resp)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status %d body %s", resp.StatusCode, body)
	}
	assertRouting(t, resp, "w1", "")
	evs := parseEvents(t, body)
	if len(evs) != 4 || evs[3].Kind != contract.KindDone {
		t.Fatalf("events = %+v", evs)
	}
	for _, ev := range evs {
		if ev.Kind == contract.KindError {
			t.Fatalf("client saw the failed attempt: %+v", ev)
		}
	}
}

func TestRetryOnQueueFullThenSucceeds(t *testing.T) {
	busy := newStatusWorker(t, http.StatusTooManyRequests)
	live := startWorker(t, testWorkerConfig(), nil)
	live.drive()
	rt := httptest.NewServer(mustServer(t, configFor(t, busy.URL, live.srv.URL)).Handler())
	t.Cleanup(rt.Close)

	resp := postJSON(t, rt.URL+"/v1/completions", completionBody(t, true))
	body := mustBody(t, resp)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status %d body %s", resp.StatusCode, body)
	}
	assertRouting(t, resp, "w1", "")
	if busy.hits.Load() != 1 {
		t.Fatalf("busy worker hits = %d", busy.hits.Load())
	}
	if got := adminState(t, rt, "w0"); got != StateHealthy {
		t.Fatalf("429 moved health to %q", got)
	}
}

func TestRetryExhaustedReturnsUnavailable(t *testing.T) {
	for _, status := range []int{http.StatusTooManyRequests, http.StatusServiceUnavailable} {
		t.Run(http.StatusText(status), func(t *testing.T) {
			a := newStatusWorker(t, status)
			b := newStatusWorker(t, status)
			rt := httptest.NewServer(mustServer(t, configFor(t, a.URL, b.URL)).Handler())
			t.Cleanup(rt.Close)

			resp := postJSON(t, rt.URL+"/v1/completions", completionBody(t, false))
			body := mustBody(t, resp)
			if resp.StatusCode != http.StatusServiceUnavailable {
				t.Fatalf("status %d body %s", resp.StatusCode, body)
			}
			if _, err := contract.ParseHTTPError(resp.StatusCode, body, resp.Header.Get("Retry-After")); err != nil {
				t.Fatalf("status %d body %s: %v", resp.StatusCode, body, err)
			}
			if a.hits.Load() != 1 || b.hits.Load() != 1 {
				t.Fatalf("hits a=%d b=%d", a.hits.Load(), b.hits.Load())
			}
		})
	}
}

func TestClientErrorsAreNotRetried(t *testing.T) {
	for _, status := range []int{http.StatusBadRequest, http.StatusRequestEntityTooLarge} {
		t.Run(http.StatusText(status), func(t *testing.T) {
			bad := newStatusWorker(t, status)
			var otherHits atomic.Int32
			live := startWorker(t, testWorkerConfig(), func(w *mockworker.Worker) http.Handler {
				next := w.Handler()
				return http.HandlerFunc(func(rw http.ResponseWriter, r *http.Request) {
					if r.URL.Path == "/v1/completions" {
						otherHits.Add(1)
					}
					next.ServeHTTP(rw, r)
				})
			})
			live.drive()
			rt := httptest.NewServer(mustServer(t, configFor(t, bad.URL, live.srv.URL)).Handler())
			t.Cleanup(rt.Close)

			resp := postJSON(t, rt.URL+"/v1/completions", completionBody(t, false))
			body := mustBody(t, resp)
			if resp.StatusCode != status {
				t.Fatalf("status %d body %s", resp.StatusCode, body)
			}
			if _, err := contract.ParseHTTPError(resp.StatusCode, body, resp.Header.Get("Retry-After")); err != nil {
				t.Fatalf("status %d body %s: %v", resp.StatusCode, body, err)
			}
			assertRouting(t, resp, "w0", "")
			if otherHits.Load() != 0 {
				t.Fatal("client error retried onto the other worker")
			}
		})
	}
}

func TestMidStreamFailureDoesNotRetry(t *testing.T) {
	dead := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			writeStubHealth(w, true)
			return
		}
		if r.URL.Path != "/v1/completions" {
			http.NotFound(w, r)
			return
		}
		_, _ = io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(sseFrame(t, "one")))
		if f, ok := w.(http.Flusher); ok {
			f.Flush()
		}
		panic(http.ErrAbortHandler)
	}))
	t.Cleanup(dead.Close)

	var otherHits atomic.Int32
	live := startWorker(t, testWorkerConfig(), func(w *mockworker.Worker) http.Handler {
		next := w.Handler()
		return http.HandlerFunc(func(rw http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/v1/completions" {
				otherHits.Add(1)
			}
			next.ServeHTTP(rw, r)
		})
	})
	live.drive()
	rt := httptest.NewServer(mustServer(t, configFor(t, dead.URL, live.srv.URL)).Handler())
	t.Cleanup(rt.Close)

	resp := postJSON(t, rt.URL+"/v1/completions", completionBody(t, true))
	body := mustBody(t, resp)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status %d body %s", resp.StatusCode, body)
	}
	assertRouting(t, resp, "w0", "")
	evs := parseEvents(t, body)
	if len(evs) != 2 || evs[0].Kind != contract.KindChunk || evs[1].Kind != contract.KindError {
		t.Fatalf("events = %+v body %s", evs, body)
	}
	if evs[1].Error.Type != TypeUpstreamFailure {
		t.Fatalf("error = %+v", evs[1].Error)
	}
	if otherHits.Load() != 0 {
		t.Fatal("mid-stream failure opened a second attempt")
	}
	if got := adminState(t, rt, "w0"); got != StateSuspect {
		t.Fatalf("state = %q, want suspect", got)
	}
}

func TestTimeToFirstByteRetriesOnce(t *testing.T) {
	hang := testWorkerConfig()
	hang.Hang = true
	stuck := startWorker(t, hang, nil)
	live := startWorker(t, testWorkerConfig(), nil)
	live.drive()

	clk := clock.NewFake(time.Unix(1_700_000_000, 0))
	rt := httptest.NewServer(mustServerClock(t, configWith(t, time.Hour, time.Second, time.Hour, stuck.srv.URL, live.srv.URL), clk).Handler())
	t.Cleanup(rt.Close)

	got := postAsync(t, rt.URL+"/v1/completions", completionBody(t, true), nil)
	waitCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := clk.BlockUntil(waitCtx, 1); err != nil {
		t.Fatal(err)
	}
	if resp := tryResp(got); resp != nil {
		t.Fatalf("returned before the clock: %d", resp.StatusCode)
	}
	clk.Advance(time.Second)
	resp := awaitResp(t, got)
	body := mustBody(t, resp)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status %d body %s", resp.StatusCode, body)
	}
	assertRouting(t, resp, "w1", "")
}

func TestMaxRetriesZeroDoesNotRetry(t *testing.T) {
	down := httptest.NewServer(http.NotFoundHandler())
	closed := down.URL
	down.Close()
	live := startWorker(t, testWorkerConfig(), nil)
	live.drive()
	cfg := configFor(t, closed, live.srv.URL)
	cfg.MaxRetries = 0
	rt := httptest.NewServer(mustServer(t, cfg).Handler())
	t.Cleanup(rt.Close)

	resp := postJSON(t, rt.URL+"/v1/completions", completionBody(t, false))
	body := mustBody(t, resp)
	if _, err := contract.ParseHTTPError(resp.StatusCode, body, resp.Header.Get("Retry-After")); err != nil {
		t.Fatalf("status %d body %s: %v", resp.StatusCode, body, err)
	}
	assertRouting(t, resp, "w0", "")
}

type statusWorker struct {
	*httptest.Server
	hits atomic.Int32
}

func newStatusWorker(t *testing.T, status int) *statusWorker {
	t.Helper()
	s := &statusWorker{}
	s.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			writeStubHealth(w, true)
			return
		}
		if r.URL.Path != "/v1/completions" {
			http.NotFound(w, r)
			return
		}
		s.hits.Add(1)
		info := contract.ErrorInfo{Type: contract.TypeUnavailable, Message: "worker is unavailable"}
		switch status {
		case http.StatusTooManyRequests:
			info = contract.ErrorInfo{Type: contract.TypeQueueFull, Message: "queue is full"}
		case http.StatusBadRequest:
			info = contract.ErrorInfo{Type: contract.TypeInvalidRequest, Message: "bad request"}
		case http.StatusRequestEntityTooLarge:
			info = contract.ErrorInfo{Type: contract.TypeRequestTooLarge, Message: "request too large"}
		}
		body, err := info.MarshalBody()
		if err != nil {
			panic(err)
		}
		w.Header().Set("Content-Type", "application/json")
		if status == http.StatusTooManyRequests || status == http.StatusServiceUnavailable {
			w.Header().Set("Retry-After", "1")
		}
		w.WriteHeader(status)
		_, _ = w.Write(body)
	}))
	t.Cleanup(s.Close)
	return s
}

func writeStubHealth(w http.ResponseWriter, ok bool) {
	h := contract.Health{Status: contract.HealthOK}
	code := http.StatusOK
	if !ok {
		h.Status = contract.HealthStarting
		code = http.StatusServiceUnavailable
	}
	body, err := h.Marshal()
	if err != nil {
		panic(err)
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_, _ = w.Write(body)
}
