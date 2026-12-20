package router

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/sanchezner/inference-router/internal/contract"
)

func TestLeastInflightPrefersTheIdleWorker(t *testing.T) {
	a := startWorker(t, testWorkerConfig(), nil)
	b := startWorker(t, testWorkerConfig(), nil)
	cfg := configPolicy(t, PolicyLeastInflight, a.srv.URL, b.srv.URL)
	s := mustServer(t, cfg)
	rt := httptest.NewServer(s.Handler())
	t.Cleanup(rt.Close)

	held := holdStream(t, rt.URL)
	defer held.Body.Close()
	if got := held.Header.Get("X-Routed-To"); got != "w0" {
		t.Fatalf("held stream routed to %q", got)
	}

	second := holdStream(t, rt.URL)
	defer second.Body.Close()
	if got := second.Header.Get("X-Routed-To"); got != "w1" {
		t.Fatalf("second request routed to %q, want idle worker", got)
	}
	if got := second.Header.Get("X-Routing-Reason"); got != PolicyLeastInflight {
		t.Fatalf("reason = %q", got)
	}
}

func TestLeastLoadPrefersTheQuieterWorker(t *testing.T) {
	busy := startWorker(t, testWorkerConfig(), nil)
	idle := startWorker(t, testWorkerConfig(), nil)
	held := holdStream(t, busy.srv.URL)
	defer held.Body.Close()
	waitStats(t, busy.srv.URL, func(st contract.Stats) bool {
		return st.RequestsRunning+st.RequestsWaiting > 0
	})

	cfg := configPolicy(t, PolicyLeastLoad, busy.srv.URL, idle.srv.URL)
	s := mustServer(t, cfg)
	s.Start()
	t.Cleanup(s.Close)
	rt := httptest.NewServer(s.Handler())
	t.Cleanup(rt.Close)

	deadline := time.Now().Add(2 * time.Second)
	var last string
	for {
		resp := holdStream(t, rt.URL)
		last = resp.Header.Get("X-Routed-To")
		reason := resp.Header.Get("X-Routing-Reason")
		resp.Body.Close()
		if last == "w1" {
			if reason != PolicyLeastLoad {
				t.Fatalf("reason = %q", reason)
			}
			return
		}
		if time.Now().After(deadline) {
			t.Fatalf("leastload kept choosing %q", last)
		}
	}
}

func TestMaxInflightSheds(t *testing.T) {
	w := startWorker(t, testWorkerConfig(), nil)
	cfg := configPolicy(t, PolicyRoundRobin, w.srv.URL)
	cfg.MaxInflight = 1
	s := mustServer(t, cfg)
	rt := httptest.NewServer(s.Handler())
	t.Cleanup(rt.Close)

	held := holdStream(t, rt.URL)
	defer held.Body.Close()

	resp := postJSON(t, rt.URL+"/v1/completions", completionBody(t, false))
	body := mustBody(t, resp)
	if resp.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("status %d body %s", resp.StatusCode, body)
	}
	if _, err := contract.ParseHTTPError(resp.StatusCode, body, resp.Header.Get("Retry-After")); err != nil {
		t.Fatalf("shed body %s: %v", body, err)
	}
}

func TestAllWorkers429ReturnsUnavailable(t *testing.T) {
	busy := newStatusWorker(t, http.StatusTooManyRequests)
	cfg := configFor(t, busy.URL)
	rt := httptest.NewServer(mustServer(t, cfg).Handler())
	t.Cleanup(rt.Close)

	resp := postJSON(t, rt.URL+"/v1/completions", completionBody(t, false))
	body := mustBody(t, resp)
	if resp.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("status %d body %s", resp.StatusCode, body)
	}
	if _, err := contract.ParseHTTPError(resp.StatusCode, body, resp.Header.Get("Retry-After")); err != nil {
		t.Fatalf("status %d body %s: %v", resp.StatusCode, body, err)
	}
}

func TestParseLeastLoadPolicy(t *testing.T) {
	cfg, err := Parse([]byte(doc(validWorkers, validTimeouts, validHealth, `"policy":"leastload"`, `"stats":{"interval":"2s"}`, `"max_inflight":8`)))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Policy != PolicyLeastLoad || cfg.StatsInterval != 2*time.Second || cfg.MaxInflight != 8 {
		t.Fatalf("cfg = %+v", cfg)
	}
	if cfg.Load != defaultLoadWeights() {
		t.Fatalf("load = %+v", cfg.Load)
	}
}

func configPolicy(t *testing.T, policy string, urls ...string) Config {
	t.Helper()
	workers := make([]string, len(urls))
	for i, u := range urls {
		quoted, err := json.Marshal(u)
		if err != nil {
			t.Fatal(err)
		}
		workers[i] = fmt.Sprintf(`{"id":"w%d","url":%s}`, i, quoted)
	}
	body := fmt.Sprintf(
		`{"workers":[%s],"timeouts":{"connect":"1s","time_to_first_byte":"5s","idle":"30s"},"health":{"interval":"1h","failures_to_eject":3,"successes_to_reinstate":2,"backoff":"5s"},"stats":{"interval":"20ms"},"policy":%q}`,
		strings.Join(workers, ","), policy,
	)
	cfg, err := Parse([]byte(body))
	if err != nil {
		t.Fatal(err)
	}
	return cfg
}

func holdStream(t *testing.T, base string) *http.Response {
	t.Helper()
	req, err := http.NewRequest(http.MethodPost, base+"/v1/completions", strings.NewReader(completionBody(t, true)))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		t.Fatalf("held stream status %d body %s", resp.StatusCode, b)
	}
	return resp
}

func waitStats(t *testing.T, base string, ok func(contract.Stats) bool) {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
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
		st, err := contract.ParseStats(body)
		if err != nil {
			t.Fatalf("stats: %v body %s", err, body)
		}
		if ok(st) {
			return
		}
		if time.Now().After(deadline) {
			t.Fatalf("stats never matched: %+v", st)
		}
	}
}
