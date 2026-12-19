package router

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"runtime"
	"sync/atomic"
	"testing"
	"time"

	"github.com/sanchezner/inference-router/internal/clock"
	"github.com/sanchezner/inference-router/internal/contract"
)

func TestActiveHealthEjectsAndReinstates(t *testing.T) {
	bad := newStubWorker(t)
	good := newStubWorker(t)
	clk := clock.NewFake(time.Unix(1_700_000_000, 0))
	cfg := healthConfig(t, time.Second, 2, 2, 4*time.Second, bad.srv.URL, good.srv.URL)
	rt, _ := startHealthRouter(t, cfg, clk)

	if got := adminState(t, rt, "w0"); got != StateHealthy {
		t.Fatalf("initial state = %q", got)
	}

	bad.setHealth(false)
	advanceProbe(t, clk, time.Second)
	waitAdminState(t, rt, "w0", StateSuspect)
	if got := adminState(t, rt, "w1"); got != StateHealthy {
		t.Fatalf("healthy peer = %q", got)
	}

	advanceProbe(t, clk, time.Second)
	waitAdminState(t, rt, "w0", StateEjected)

	resp := postJSON(t, rt.URL+"/v1/completions", completionBody(t, false))
	body := mustBody(t, resp)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status %d body %s", resp.StatusCode, body)
	}
	assertRouting(t, resp, "w1", "")
	if bad.hits.n() != 0 {
		t.Fatal("ejected worker still received a completion")
	}

	advanceProbe(t, clk, time.Second)
	if got := adminState(t, rt, "w0"); got != StateEjected {
		t.Fatalf("interval probe reinstated early: %q", got)
	}

	bad.setHealth(true)
	advanceProbe(t, clk, 4*time.Second)
	waitAdminState(t, rt, "w0", StateEjected)
	advanceProbe(t, clk, 4*time.Second)
	waitAdminState(t, rt, "w0", StateHealthy)

	var sawEjected bool
	for range 4 {
		resp := postJSON(t, rt.URL+"/v1/completions", completionBody(t, false))
		mustBody(t, resp)
		if resp.Header.Get("X-Routed-To") == "w0" {
			sawEjected = true
		}
	}
	if !sawEjected {
		t.Fatal("reinstated worker never chosen")
	}
}

func TestPassiveFailuresEjectAndSkip(t *testing.T) {
	down := newStubWorker(t)
	down.setComplete(http.StatusServiceUnavailable)
	live := newStubWorker(t)
	cfg := healthConfig(t, time.Hour, 2, 2, 5*time.Second, down.srv.URL, live.srv.URL)
	s := mustServer(t, cfg)
	rt := httptest.NewServer(s.Handler())
	t.Cleanup(rt.Close)

	first := postJSON(t, rt.URL+"/v1/completions", completionBody(t, false))
	mustBody(t, first)
	assertRouting(t, first, "w0", "")
	if first.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("first status %d", first.StatusCode)
	}
	if got := adminState(t, rt, "w0"); got != StateSuspect {
		t.Fatalf("after one failure state = %q", got)
	}

	second := postJSON(t, rt.URL+"/v1/completions", completionBody(t, false))
	mustBody(t, second)
	assertRouting(t, second, "w1", "")
	if second.StatusCode != http.StatusOK {
		t.Fatalf("second status %d", second.StatusCode)
	}

	third := postJSON(t, rt.URL+"/v1/completions", completionBody(t, false))
	mustBody(t, third)
	assertRouting(t, third, "w0", "")
	if got := adminState(t, rt, "w0"); got != StateEjected {
		t.Fatalf("after two failures state = %q", got)
	}

	fourth := postJSON(t, rt.URL+"/v1/completions", completionBody(t, false))
	mustBody(t, fourth)
	assertRouting(t, fourth, "w1", "")
	if down.hits.n() != 2 {
		t.Fatalf("down worker hits = %d", down.hits.n())
	}
}

func TestQueueFullDoesNotMoveHealth(t *testing.T) {
	busy := newStubWorker(t)
	busy.setComplete(http.StatusTooManyRequests)
	cfg := healthConfig(t, time.Hour, 1, 1, 5*time.Second, busy.srv.URL)
	rt := httptest.NewServer(mustServer(t, cfg).Handler())
	t.Cleanup(rt.Close)

	for range 3 {
		resp := postJSON(t, rt.URL+"/v1/completions", completionBody(t, false))
		body := mustBody(t, resp)
		if _, err := contract.ParseHTTPError(resp.StatusCode, body, resp.Header.Get("Retry-After")); err != nil {
			t.Fatalf("status %d body %s: %v", resp.StatusCode, body, err)
		}
	}
	if got := adminState(t, rt, "w0"); got != StateHealthy {
		t.Fatalf("state after 429s = %q", got)
	}
}

func TestDrainRemovesOneWorker(t *testing.T) {
	a := newStubWorker(t)
	b := newStubWorker(t)
	cfg := healthConfig(t, time.Hour, 3, 2, 5*time.Second, a.srv.URL, b.srv.URL)
	rt := httptest.NewServer(mustServer(t, cfg).Handler())
	t.Cleanup(rt.Close)

	drain := postDrain(t, rt.URL, "w0")
	if drain.StatusCode != http.StatusOK {
		t.Fatalf("drain status %d", drain.StatusCode)
	}
	if got := adminState(t, rt, "w0"); got != StateDraining {
		t.Fatalf("drained state = %q", got)
	}
	if got := adminState(t, rt, "w1"); got != StateHealthy {
		t.Fatalf("peer state = %q", got)
	}

	for range 3 {
		resp := postJSON(t, rt.URL+"/v1/completions", completionBody(t, false))
		body := mustBody(t, resp)
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status %d body %s", resp.StatusCode, body)
		}
		assertRouting(t, resp, "w1", "")
	}
	if a.hits.n() != 0 {
		t.Fatal("draining worker received a new completion")
	}

	missing := postDrain(t, rt.URL, "nope")
	if missing.StatusCode != http.StatusNotFound {
		t.Fatalf("unknown drain status %d", missing.StatusCode)
	}
}

func TestDrainLeavesInflightStream(t *testing.T) {
	a := startWorker(t, testWorkerConfig(), nil)
	b := startWorker(t, testWorkerConfig(), nil)
	b.drive()
	cfg := healthConfig(t, time.Hour, 3, 2, 5*time.Second, a.srv.URL, b.srv.URL)
	rt := httptest.NewServer(mustServer(t, cfg).Handler())
	t.Cleanup(rt.Close)

	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	resp := postWhenReady(t, ctx, rt.URL+"/v1/completions", completionBody(t, true))
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		t.Fatalf("status %d body %s", resp.StatusCode, body)
	}
	assertRouting(t, resp, "w0", "")
	waitMockStats(t, a.srv.URL, func(st contract.Stats) bool { return st.BlocksFree < st.BlocksTotal })

	drain := postDrain(t, rt.URL, "w0")
	if drain.StatusCode != http.StatusOK {
		t.Fatalf("drain status %d", drain.StatusCode)
	}

	a.step()
	events, errs := readEvents(ctx, resp.Body)
	select {
	case ev := <-events:
		if ev.Kind != contract.KindChunk {
			t.Fatalf("event after drain = %+v", ev)
		}
	case err := <-errs:
		t.Fatalf("stream ended after drain: %v", err)
	case <-time.After(5 * time.Second):
		t.Fatal("in-flight stream produced no event after drain")
	}

	next := postJSON(t, rt.URL+"/v1/completions", completionBody(t, false))
	mustBody(t, next)
	assertRouting(t, next, "w1", "")
}

func TestNoEligibleWorkerReturnsUnavailable(t *testing.T) {
	a := newStubWorker(t)
	b := newStubWorker(t)
	cfg := healthConfig(t, time.Hour, 3, 2, 5*time.Second, a.srv.URL, b.srv.URL)
	rt := httptest.NewServer(mustServer(t, cfg).Handler())
	t.Cleanup(rt.Close)

	if postDrain(t, rt.URL, "w0").StatusCode != http.StatusOK {
		t.Fatal("drain w0")
	}
	if postDrain(t, rt.URL, "w1").StatusCode != http.StatusOK {
		t.Fatal("drain w1")
	}

	resp := postJSON(t, rt.URL+"/v1/completions", completionBody(t, false))
	body := mustBody(t, resp)
	if _, err := contract.ParseHTTPError(resp.StatusCode, body, resp.Header.Get("Retry-After")); err != nil {
		t.Fatalf("status %d body %s: %v", resp.StatusCode, body, err)
	}
	if resp.Header.Get("X-Routed-To") != "" {
		t.Fatalf("routed with no eligible worker: %q", resp.Header.Get("X-Routed-To"))
	}
}

type stubWorker struct {
	srv      *httptest.Server
	healthOK atomic.Bool
	complete atomic.Int32
	hits     atomicHits
}

func newStubWorker(t *testing.T) *stubWorker {
	t.Helper()
	s := &stubWorker{}
	s.healthOK.Store(true)
	s.complete.Store(http.StatusOK)
	s.srv = httptest.NewServer(s)
	t.Cleanup(s.srv.Close)
	return s
}

func (s *stubWorker) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	switch r.URL.Path {
	case "/health":
		h := contract.Health{Status: contract.HealthOK}
		code := http.StatusOK
		if !s.healthOK.Load() {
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
	case "/v1/completions":
		s.hits.add()
		status := int(s.complete.Load())
		if status == http.StatusOK {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"ok":true}`))
			return
		}
		info := contract.ErrorInfo{Type: contract.TypeUnavailable, Message: "worker is unavailable"}
		if status == http.StatusTooManyRequests {
			info = contract.ErrorInfo{Type: contract.TypeQueueFull, Message: "queue is full"}
		}
		body, err := info.MarshalBody()
		if err != nil {
			panic(err)
		}
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("Retry-After", "1")
		w.WriteHeader(status)
		_, _ = w.Write(body)
	default:
		http.NotFound(w, r)
	}
}

func (s *stubWorker) setHealth(ok bool) { s.healthOK.Store(ok) }

func (s *stubWorker) setComplete(status int) { s.complete.Store(int32(status)) }

func healthConfig(t *testing.T, interval time.Duration, failures, successes int, backoff time.Duration, urls ...string) Config {
	t.Helper()
	workers := make([]map[string]string, len(urls))
	for i, u := range urls {
		workers[i] = map[string]string{"id": fmt.Sprintf("w%d", i), "url": u}
	}
	raw, err := json.Marshal(map[string]any{
		"workers": workers,
		"timeouts": map[string]string{
			"connect":            "1s",
			"time_to_first_byte": "5s",
			"idle":               "30s",
		},
		"health": map[string]any{
			"interval":               interval.String(),
			"failures_to_eject":      failures,
			"successes_to_reinstate": successes,
			"backoff":                backoff.String(),
		},
		"policy": "roundrobin",
	})
	if err != nil {
		t.Fatal(err)
	}
	cfg, err := Parse(raw)
	if err != nil {
		t.Fatal(err)
	}
	return cfg
}

func startHealthRouter(t *testing.T, cfg Config, clk *clock.Fake) (*httptest.Server, *Server) {
	t.Helper()
	s := mustServerClock(t, cfg, clk)
	s.Start()
	t.Cleanup(s.Close)
	rt := httptest.NewServer(s.Handler())
	t.Cleanup(rt.Close)
	return rt, s
}

func advanceProbe(t *testing.T, clk *clock.Fake, d time.Duration) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := clk.BlockUntil(ctx, 1); err != nil {
		t.Fatal(err)
	}
	clk.Advance(d)
}

func waitAdminState(t *testing.T, rt *httptest.Server, id, want string) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	var last string
	for {
		last = adminState(t, rt, id)
		if last == want {
			return
		}
		if time.Now().After(deadline) {
			t.Fatalf("worker %s state = %q, want %q", id, last, want)
		}
		runtime.Gosched()
	}
}

func adminState(t *testing.T, rt *httptest.Server, id string) string {
	t.Helper()
	resp, err := rt.Client().Get(rt.URL + "/admin/workers")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	var listed workerList
	if err := json.Unmarshal(raw, &listed); err != nil {
		t.Fatalf("admin %s: %v", raw, err)
	}
	for _, w := range listed.Workers {
		if w.ID == id {
			return w.State
		}
	}
	t.Fatalf("worker %s missing from %s", id, raw)
	return ""
}

func postDrain(t *testing.T, base, id string) *http.Response {
	t.Helper()
	resp, err := http.Post(base+"/admin/workers/"+id+"/drain", "application/json", nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { resp.Body.Close() })
	return resp
}
