// measures added per-token latency
package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"runtime"
	"sort"
	"sync"
	"time"

	"github.com/sanchezner/inference-router/internal/clock"
	"github.com/sanchezner/inference-router/internal/contract"
	"github.com/sanchezner/inference-router/internal/mockworker"
	"github.com/sanchezner/inference-router/internal/router"
)

func main() {
	if err := run(); err != nil {
		fmt.Fprintf(os.Stderr, "overhead: %v\n", err)
		os.Exit(1)
	}
}

func run() error {
	outPath := flag.String("out", "bench/results/2026-12-19-overhead.json", "result file")
	seed := flag.Uint64("seed", 1, "mock worker seed")
	maxTokens := flag.Int("max-tokens", 16, "tokens per completion")
	warmupN := flag.Int("warmup", 8, "requests discarded before each measurement")
	perLevel := flag.Int("requests", 24, "measured requests per concurrency level")
	flag.Parse()

	levels := []int{1, 8, 32, 64}
	mock, stopMock, err := startMock(*seed)
	if err != nil {
		return err
	}
	defer stopMock()
	rt, stopRouter, err := startRouter(mock)
	if err != nil {
		return err
	}
	defer stopRouter()

	client := &http.Client{Transport: &http.Transport{
		MaxIdleConns:        128,
		MaxIdleConnsPerHost: 128,
		IdleConnTimeout:     30 * time.Second,
	}}
	defer client.CloseIdleConnections()

	body, err := json.Marshal(map[string]any{
		"model": "mock", "prompt": "overhead", "max_tokens": *maxTokens, "stream": true,
	})
	if err != nil {
		return err
	}

	result := resultFile{
		Measurement: "router-overhead",
		Testbed:     "mock-uncalibrated",
		GoVersion:   runtime.Version(),
		Seed:        *seed,
		TimeScale:   1,
		Methodology: methodology{
			Metric:        "inter-token latency of content SSE events after the first",
			Comparison:    "same request body, direct to the mock versus through the router",
			Warmup:        *warmupN,
			Requests:      *perLevel,
			MaxTokens:     *maxTokens,
			Concurrency:   levels,
			Arrival:       "closed-loop at fixed concurrency; this measures copy cost, not queueing under open-loop load",
			MockLatencies: "DefaultConfig at time-scale 1: prefill 200us/uncached token, decode 20ms + 500us per running sequence",
		},
	}

	for _, n := range levels {
		if _, err := measure(client, mock+"/v1/completions", body, n, *warmupN); err != nil {
			return fmt.Errorf("direct warmup concurrency %d: %w", n, err)
		}
		directSamples, err := measure(client, mock+"/v1/completions", body, n, *perLevel)
		if err != nil {
			return fmt.Errorf("direct concurrency %d: %w", n, err)
		}
		if _, err := measure(client, rt+"/v1/completions", body, n, *warmupN); err != nil {
			return fmt.Errorf("router warmup concurrency %d: %w", n, err)
		}
		routerSamples, err := measure(client, rt+"/v1/completions", body, n, *perLevel)
		if err != nil {
			return fmt.Errorf("router concurrency %d: %w", n, err)
		}
		direct := summarize(directSamples)
		proxied := summarize(routerSamples)
		added := latencySummary{
			ITLp50Ms: proxied.ITLp50Ms - direct.ITLp50Ms,
			ITLp99Ms: proxied.ITLp99Ms - direct.ITLp99Ms,
			Samples:  proxied.Samples,
		}
		result.Levels = append(result.Levels, levelResult{
			Concurrency: n,
			Direct:      direct,
			Router:      proxied,
			Added:       added,
		})
		fmt.Printf("concurrency %d  direct p50/p99 %.3f/%.3f ms  router p50/p99 %.3f/%.3f ms  added p50/p99 %.3f/%.3f ms\n",
			n, direct.ITLp50Ms, direct.ITLp99Ms, proxied.ITLp50Ms, proxied.ITLp99Ms, added.ITLp50Ms, added.ITLp99Ms)
	}

	raw, err := json.MarshalIndent(result, "", "  ")
	if err != nil {
		return err
	}
	raw = append(raw, '\n')
	if err := os.MkdirAll("bench/results", 0o755); err != nil {
		return err
	}
	return os.WriteFile(*outPath, raw, 0o644)
}

type resultFile struct {
	Measurement string        `json:"measurement"`
	Testbed     string        `json:"testbed"`
	GoVersion   string        `json:"go_version"`
	Seed        uint64        `json:"seed"`
	TimeScale   float64       `json:"time_scale"`
	Methodology methodology   `json:"methodology"`
	Levels      []levelResult `json:"levels"`
}

type methodology struct {
	Metric        string `json:"metric"`
	Comparison    string `json:"comparison"`
	Warmup        int    `json:"warmup_requests"`
	Requests      int    `json:"requests_per_level"`
	MaxTokens     int    `json:"max_tokens"`
	Concurrency   []int  `json:"concurrency"`
	Arrival       string `json:"arrival"`
	MockLatencies string `json:"mock_latencies"`
}

type levelResult struct {
	Concurrency int            `json:"concurrency"`
	Direct      latencySummary `json:"direct"`
	Router      latencySummary `json:"router"`
	Added       latencySummary `json:"added"`
}

type latencySummary struct {
	ITLp50Ms float64 `json:"itl_p50_ms"`
	ITLp99Ms float64 `json:"itl_p99_ms"`
	Samples  int     `json:"samples"`
}

func startMock(seed uint64) (string, func(), error) {
	cfg := mockworker.DefaultConfig()
	cfg.Seed = seed
	cfg.TimeScale = 1
	w, err := mockworker.New(cfg, clock.System{})
	if err != nil {
		return "", nil, err
	}
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- w.Run(ctx) }()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		cancel()
		return "", nil, err
	}
	srv := &http.Server{Handler: w.Handler(), ReadHeaderTimeout: 10 * time.Second}
	go func() { _ = srv.Serve(ln) }()
	stop := func() {
		shCtx, shCancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer shCancel()
		_ = srv.Shutdown(shCtx)
		cancel()
		<-done
	}
	return "http://" + ln.Addr().String(), stop, nil
}

func startRouter(workerURL string) (string, func(), error) {
	cfgJSON := fmt.Sprintf(
		`{"workers":[{"id":"w0","url":%q}],"timeouts":{"connect":"1s","time_to_first_byte":"5s","idle":"30s"},"health":{"interval":"1h","failures_to_eject":3,"successes_to_reinstate":2,"backoff":"5s"},"policy":"roundrobin"}`,
		workerURL,
	)
	cfg, err := router.Parse([]byte(cfgJSON))
	if err != nil {
		return "", nil, err
	}
	s, err := router.New(cfg)
	if err != nil {
		return "", nil, err
	}
	s.Start()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		s.Close()
		return "", nil, err
	}
	stopCh := make(chan struct{})
	done := make(chan error, 1)
	go func() { done <- router.Serve(ln, s.Handler(), cfg.Shutdown, stopCh) }()
	stop := func() {
		close(stopCh)
		<-done
		s.Close()
	}
	base := "http://" + ln.Addr().String()
	deadline := time.Now().Add(5 * time.Second)
	for {
		resp, err := http.Get(base + "/health")
		if err == nil {
			resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				return base, stop, nil
			}
		}
		if time.Now().After(deadline) {
			stop()
			return "", nil, fmt.Errorf("router did not become healthy")
		}
		runtime.Gosched()
	}
}

func measure(client *http.Client, url string, body []byte, concurrency, n int) ([]float64, error) {
	if n < 1 {
		return nil, fmt.Errorf("requests must be >= 1")
	}
	jobs := make(chan struct{}, n)
	for range n {
		jobs <- struct{}{}
	}
	close(jobs)

	var (
		mu      sync.Mutex
		samples []float64
		errOnce sync.Once
		fail    error
	)
	var wg sync.WaitGroup
	wg.Add(concurrency)
	for range concurrency {
		go func() {
			defer wg.Done()
			for range jobs {
				itls, err := oneStream(client, url, body)
				if err != nil {
					errOnce.Do(func() { fail = err })
					return
				}
				mu.Lock()
				samples = append(samples, itls...)
				mu.Unlock()
			}
		}()
	}
	wg.Wait()
	if fail != nil {
		return nil, fail
	}
	if len(samples) == 0 {
		return nil, fmt.Errorf("no inter-token samples")
	}
	return samples, nil
}

func oneStream(client *http.Client, url string, body []byte) ([]float64, error) {
	resp, err := client.Post(url, "application/json", bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(resp.Body)
		return nil, fmt.Errorf("status %d body %s", resp.StatusCode, b)
	}
	r := bufio.NewReader(resp.Body)
	var stamps []time.Time
	for {
		ev, err := contract.ReadEvent(context.Background(), r)
		if err == io.EOF {
			break
		}
		if err != nil {
			return nil, err
		}
		if ev.Kind == contract.KindChunk {
			stamps = append(stamps, time.Now())
		}
		if ev.Kind == contract.KindError {
			return nil, fmt.Errorf("stream error %s", ev.Error.Type)
		}
	}
	if len(stamps) < 2 {
		return nil, fmt.Errorf("stream produced %d content events", len(stamps))
	}
	itls := make([]float64, 0, len(stamps)-1)
	for i := 1; i < len(stamps); i++ {
		itls = append(itls, float64(stamps[i].Sub(stamps[i-1]))/float64(time.Millisecond))
	}
	return itls, nil
}

func summarize(samples []float64) latencySummary {
	cp := append([]float64(nil), samples...)
	sort.Float64s(cp)
	return latencySummary{
		ITLp50Ms: percentile(cp, 0.50),
		ITLp99Ms: percentile(cp, 0.99),
		Samples:  len(cp),
	}
}

func percentile(sorted []float64, p float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	idx := int(float64(len(sorted))*p+0.999999) - 1
	if idx < 0 {
		idx = 0
	}
	if idx >= len(sorted) {
		idx = len(sorted) - 1
	}
	return sorted[idx]
}
