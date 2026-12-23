package router

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/sanchezner/inference-router/internal/clock"
)

func TestMetricsAndRequestLogFollowAStream(t *testing.T) {
	lw := startWorker(t, testWorkerConfig(), nil)
	lw.drive()
	s := mustServer(t, configFor(t, lw.srv.URL))
	var logs bytes.Buffer
	s.obs.log = &logs
	rt := httptest.NewServer(s.Handler())
	t.Cleanup(rt.Close)

	resp := postJSON(t, rt.URL+"/v1/completions", completionBody(t, true))
	body := mustBody(t, resp)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status %d body %s", resp.StatusCode, body)
	}

	metrics := scrapeMetrics(t, rt)
	for _, name := range []string{
		"router_requests_total",
		"router_routing_reason_total",
		"router_ttft_seconds",
		"router_itl_seconds",
		"router_inflight",
		"router_ejections_total",
		"router_retries_total",
		"router_upstream_errors_total",
		"router_prefix_index_nodes",
		"router_prefix_predictions",
	} {
		if !strings.Contains(metrics, name) {
			t.Fatalf("metrics missing %s:\n%s", name, metrics)
		}
	}
	if !strings.Contains(metrics, `router_requests_total{status="200",worker="w0"} 1`) {
		t.Fatalf("request count missing:\n%s", metrics)
	}
	if !strings.Contains(metrics, `router_routing_reason_total{reason="roundrobin"} 1`) {
		t.Fatalf("routing reason missing:\n%s", metrics)
	}
	if !strings.Contains(metrics, "router_ttft_seconds_count 1") {
		t.Fatalf("ttft sample missing:\n%s", metrics)
	}
	if !strings.Contains(metrics, "router_itl_seconds_count ") || strings.Contains(metrics, "router_itl_seconds_count 0") {
		t.Fatalf("itl sample missing:\n%s", metrics)
	}

	var line requestLog
	if err := json.Unmarshal(bytes.TrimSpace(logs.Bytes()), &line); err != nil {
		t.Fatalf("log %q: %v", logs.Bytes(), err)
	}
	if line.RequestID == "" || line.Received == "" || line.FirstByte == "" || line.Finished == "" {
		t.Fatalf("timeline = %+v", line)
	}
	if line.Status != http.StatusOK || line.Outcome != "finished" {
		t.Fatalf("log result = %+v", line)
	}
	if len(line.Routes) != 1 || line.Routes[0].Worker != "w0" || line.Routes[0].Reason != PolicyRoundRobin {
		t.Fatalf("routes = %+v", line.Routes)
	}
	if len(line.Routes[0].Scores) != 1 || line.Routes[0].Scores[0].ID != "w0" {
		t.Fatalf("scores = %+v", line.Routes[0].Scores)
	}
}

func TestRetryIncrementsRetryAndUpstreamMetrics(t *testing.T) {
	live := startWorker(t, testWorkerConfig(), nil)
	live.drive()
	down := httptest.NewServer(http.NotFoundHandler())
	closed := down.URL
	down.Close()

	s := mustServer(t, configFor(t, closed, live.srv.URL))
	rt := httptest.NewServer(s.Handler())
	t.Cleanup(rt.Close)

	resp := postJSON(t, rt.URL+"/v1/completions", completionBody(t, false))
	body := mustBody(t, resp)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status %d body %s", resp.StatusCode, body)
	}
	metrics := scrapeMetrics(t, rt)
	if !strings.Contains(metrics, "router_retries_total 1") {
		t.Fatalf("retry count missing:\n%s", metrics)
	}
	if !strings.Contains(metrics, "router_upstream_errors_total 1") {
		t.Fatalf("upstream error missing:\n%s", metrics)
	}
	if !strings.Contains(metrics, `router_requests_total{status="200",worker="w1"} 1`) {
		t.Fatalf("retry worker missing:\n%s", metrics)
	}
}

func TestPrefixPredictionsAppearInMetrics(t *testing.T) {
	lw := startWorker(t, testWorkerConfig(), nil)
	cfg := configPolicy(t, PolicyPrefixAware, lw.srv.URL)
	cfg.Prefix.ChunkChars = 64
	s := mustServer(t, cfg)
	rt := httptest.NewServer(s.Handler())
	t.Cleanup(rt.Close)

	prompt := strings.Repeat("ab", 128)
	body := promptBody(t, prompt, true)
	completeStream(t, lw, rt.URL, body)
	completeStream(t, lw, rt.URL, body)

	metrics := scrapeMetrics(t, rt)
	if !strings.Contains(metrics, `router_prefix_predictions{result="tp"} 1`) {
		t.Fatalf("true positive missing:\n%s", metrics)
	}
	if strings.Contains(metrics, "router_prefix_index_nodes 0") || strings.Contains(metrics, "router_prefix_index_nodes 1\n") {
		t.Fatalf("prefix index stayed empty:\n%s", metrics)
	}
}

func TestEjectionIncrementsMetric(t *testing.T) {
	bad := newStubWorker(t)
	good := newStubWorker(t)
	clk := clock.NewFake(time.Unix(1_700_000_000, 0))
	cfg := healthConfig(t, time.Second, 2, 2, 4*time.Second, bad.srv.URL, good.srv.URL)
	rt, _ := startHealthRouter(t, cfg, clk)

	bad.setHealth(false)
	advanceProbe(t, clk, time.Second)
	waitAdminState(t, rt, "w0", StateSuspect)
	advanceProbe(t, clk, time.Second)
	waitAdminState(t, rt, "w0", StateEjected)

	metrics := scrapeMetrics(t, rt)
	if !strings.Contains(metrics, "router_ejections_total 1") {
		t.Fatalf("ejection missing:\n%s", metrics)
	}
}

func scrapeMetrics(t *testing.T, rt *httptest.Server) string {
	t.Helper()
	resp, err := rt.Client().Get(rt.URL + "/metrics")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("metrics status %d", resp.StatusCode)
	}
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	return string(raw)
}
