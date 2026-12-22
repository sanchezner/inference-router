package main

import (
	"context"
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/sanchezner/inference-router/internal/clock"
	"github.com/sanchezner/inference-router/internal/mockworker"
	"github.com/sanchezner/inference-router/internal/router"
)

func TestPercentileAndCV(t *testing.T) {
	got := percentile([]float64{1, 2, 3, 4, 5}, 0.50)
	if got != 3 {
		t.Fatalf("p50 = %v", got)
	}
	cv := coeffVar(map[string]int{"w0": 10, "w1": 10})
	if cv != 0 {
		t.Fatalf("equal split cv = %v", cv)
	}
	cv = coeffVar(map[string]int{"w0": 20, "w1": 0})
	if cv == 0 {
		t.Fatal("uneven split should have positive cv")
	}
}

func TestPredictionScoresTheMeasurementWindow(t *testing.T) {
	start := time.Now()
	samples := []sample{
		{kept: true, ok: true, sawPrefix: true, predicted: 4, cached: 32, promptTok: 80, ttftMs: 10, e2eMs: 40, finish: start.Add(time.Millisecond)},
		{kept: true, ok: true, sawPrefix: true, predicted: 4, cached: 0, promptTok: 80, ttftMs: 12, e2eMs: 40, finish: start.Add(time.Millisecond)},
		{kept: true, ok: true, sawPrefix: true, predicted: 0, cached: 16, promptTok: 80, ttftMs: 11, e2eMs: 40, finish: start.Add(time.Millisecond)},
		{kept: true, ok: true, sawPrefix: true, predicted: 0, cached: 0, promptTok: 80, ttftMs: 9, e2eMs: 40, finish: start.Add(time.Millisecond)},
		{kept: false, ok: true, sawPrefix: true, predicted: 4, cached: 32, promptTok: 80, ttftMs: 9, e2eMs: 40, finish: start.Add(time.Millisecond)},
	}
	got := summarize(samples, start, 1, 0, 1000, 1000, 1)
	if !got.Prediction.Scored || got.Prediction.TP != 1 || got.Prediction.FP != 1 || got.Prediction.FN != 1 {
		t.Fatalf("prediction = %+v", got.Prediction)
	}
	if got.Prediction.Precision != 0.5 || got.Prediction.Recall != 0.5 {
		t.Fatalf("precision %v recall %v", got.Prediction.Precision, got.Prediction.Recall)
	}
	if got.CacheHitRate <= 0 {
		t.Fatalf("cache hit rate = %v", got.CacheHitRate)
	}
}

func TestReplayAgainstRouter(t *testing.T) {
	mockURL, stopMock := startMock(t)
	defer stopMock()
	routerURL, stopRouter := startRouter(t, mockURL)
	defer stopRouter()

	dir := t.TempDir()
	trace := filepath.Join(dir, "trace.jsonl")
	f, err := os.Create(trace)
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 6; i++ {
		row := map[string]any{
			"t": float64(i) * 0.05, "id": fmt.Sprintf("t-%d", i), "model": "mock",
			"prompt": "replay-test-prompt", "max_tokens": 4, "stream": true, "class": "short",
		}
		if err := json.NewEncoder(f).Encode(row); err != nil {
			t.Fatal(err)
		}
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	rows, err := readTrace(trace)
	if err != nil {
		t.Fatal(err)
	}
	sum, err := replay(routerURL+"/v1/completions", rows, 0, 400*time.Millisecond, 10*time.Second, 2000, 5000, 1)
	if err != nil {
		t.Fatal(err)
	}
	if sum.Completed != sum.Requests || sum.Requests == 0 {
		t.Fatalf("summary = %+v", sum)
	}
	if sum.TTFT.N == 0 || sum.E2E.P50 <= 0 {
		t.Fatalf("missing latency samples: %+v", sum)
	}
	if sum.FinishPerS <= 0 {
		t.Fatalf("finish_per_s = %v", sum.FinishPerS)
	}
}

func startMock(t *testing.T) (string, func()) {
	t.Helper()
	cfg := mockworker.DefaultConfig()
	cfg.TimeScale = 20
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
	go func() { _ = srv.Serve(ln) }()
	return "http://" + ln.Addr().String(), func() {
		shCtx, shCancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer shCancel()
		_ = srv.Shutdown(shCtx)
		cancel()
		<-done
	}
}

func startRouter(t *testing.T, workerURL string) (string, func()) {
	t.Helper()
	cfgJSON := fmt.Sprintf(
		`{"workers":[{"id":"w0","url":%q}],"timeouts":{"connect":"1s","time_to_first_byte":"5s","idle":"30s"},"health":{"interval":"1h","failures_to_eject":3,"successes_to_reinstate":2,"backoff":"5s"},"policy":"roundrobin"}`,
		workerURL,
	)
	cfg, err := router.Parse([]byte(cfgJSON))
	if err != nil {
		t.Fatal(err)
	}
	s, err := router.New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	s.Start()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	stopCh := make(chan struct{})
	done := make(chan error, 1)
	go func() { done <- router.Serve(ln, s.Handler(), cfg.Shutdown, stopCh) }()
	base := "http://" + ln.Addr().String()
	deadline := time.Now().Add(5 * time.Second)
	for {
		resp, err := http.Get(base + "/health")
		if err == nil {
			resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				return base, func() {
					close(stopCh)
					<-done
					s.Close()
				}
			}
		}
		if time.Now().After(deadline) {
			t.Fatal("router did not become healthy")
		}
		time.Sleep(10 * time.Millisecond)
	}
}
