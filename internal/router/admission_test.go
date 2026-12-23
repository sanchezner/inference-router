package router

import (
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/sanchezner/inference-router/internal/contract"
)

func TestServiceRateMatchesASteadyWorker(t *testing.T) {
	var r serviceRate
	for range 100 {
		r.observe(100*time.Millisecond, true, 4)
	}
	got, ok := r.perSecond()
	if !ok || math.Abs(got-40) > 0.01 {
		t.Fatalf("rate = %v %v, want 40", got, ok)
	}
}

func TestServiceRateIgnoresAnOccasionalQueue(t *testing.T) {
	var r serviceRate
	for i := range 200 {
		r.observe(50*time.Millisecond, i%20 == 0, 1)
	}
	if got, ok := r.perSecond(); ok {
		t.Fatalf("rate %v believed from a queue present 5%% of the time", got)
	}
}

func TestServiceRateForgetsAfterTheBacklogClears(t *testing.T) {
	var r serviceRate
	for range 40 {
		r.observe(100*time.Millisecond, true, 4)
	}
	for range 50 {
		r.observe(100*time.Millisecond, false, 1)
	}
	if got, ok := r.perSecond(); ok {
		t.Fatalf("stale rate %v still believed", got)
	}
}

func TestTryBeginNeverPassesTheCap(t *testing.T) {
	s := mustServer(t, configFor(t, "http://127.0.0.1:1"))
	var won atomic.Int32
	var wg sync.WaitGroup
	for range 64 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if s.stats.tryBegin(0, 3) {
				won.Add(1)
			}
		}()
	}
	wg.Wait()
	if won.Load() != 3 {
		t.Fatalf("admitted %d, cap 3", won.Load())
	}
}

func TestWorkerCapSheds429(t *testing.T) {
	a := startWorker(t, testWorkerConfig(), nil)
	b := startWorker(t, testWorkerConfig(), nil)
	cfg := configPolicy(t, PolicyRoundRobin, a.srv.URL, b.srv.URL)
	cfg.MaxInflightPerWorker = 1
	rt := httptest.NewServer(mustServer(t, cfg).Handler())
	t.Cleanup(rt.Close)

	first := holdStream(t, rt.URL)
	defer first.Body.Close()
	second := holdStream(t, rt.URL)
	defer second.Body.Close()

	assertShed(t, rt.URL)
	assertMetric(t, rt.URL, `router_shed_total{reason="worker_cap"} 1`)
}

func TestQueueBudgetShedsABacklog(t *testing.T) {
	// a worker that always reports 100 waiting and finishes one request per poll
	var polls atomic.Int32
	stub := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/stats" {
			w.WriteHeader(http.StatusOK)
			return
		}
		body, err := contract.Stats{
			ContractVersion: contract.Version,
			InstanceID:      "stub",
			ModelID:         "mock",
			Dtype:           "fp32",
			Device:          "mock",
			BlockSize:       16,
			BlocksTotal:     10,
			BlocksFree:      10,
			RequestsWaiting: 100,
			Counters:        contract.Counters{RequestsFinished: int(polls.Add(1))},
		}.Marshal()
		if err != nil {
			t.Error(err)
			return
		}
		_, _ = w.Write(body)
	}))
	t.Cleanup(stub.Close)

	cfg := configPolicy(t, PolicyLeastLoad, stub.URL)
	cfg.QueueBudget = 100 * time.Millisecond
	s := mustServer(t, cfg)
	s.Start()
	t.Cleanup(s.Close)
	rt := httptest.NewServer(s.Handler())
	t.Cleanup(rt.Close)

	deadline := time.Now().Add(5 * time.Second)
	for s.stats.snapshots([]string{"w0"}, []bool{true})[0].Wait <= cfg.QueueBudget {
		if time.Now().After(deadline) {
			t.Fatal("estimate never passed the budget")
		}
		time.Sleep(20 * time.Millisecond)
	}
	assertShed(t, rt.URL)
	assertMetric(t, rt.URL, `router_shed_total{reason="queue_budget"} 1`)
}

func TestParseAdmission(t *testing.T) {
	cfg, err := Parse([]byte(doc(validWorkers, validTimeouts, validHealth, validPolicy, `"max_inflight_per_worker":8`, `"queue_budget":"200ms"`)))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.MaxInflightPerWorker != 8 || cfg.QueueBudget != 200*time.Millisecond {
		t.Fatalf("cfg = %+v", cfg)
	}
	for _, bad := range []string{`"max_inflight_per_worker":-1`, `"queue_budget":"0s"`} {
		if _, err := Parse([]byte(doc(validWorkers, validTimeouts, validHealth, validPolicy, bad))); err == nil {
			t.Fatalf("%s was accepted", bad)
		}
	}
}

func assertShed(t *testing.T, base string) {
	t.Helper()
	resp := postJSON(t, base+"/v1/completions", completionBody(t, false))
	body := mustBody(t, resp)
	if resp.StatusCode != http.StatusTooManyRequests {
		t.Fatalf("status %d body %s", resp.StatusCode, body)
	}
	if _, err := contract.ParseHTTPError(resp.StatusCode, body, resp.Header.Get("Retry-After")); err != nil {
		t.Fatalf("shed body %s: %v", body, err)
	}
}

func assertMetric(t *testing.T, base, line string) {
	t.Helper()
	resp, err := http.Get(base + "/metrics")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(body), line) {
		t.Fatalf("metrics missing %q", line)
	}
}
