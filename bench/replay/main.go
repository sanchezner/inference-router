// Temporary open-loop HTTP replay client for mock experiments.
// Removed when the engine repo publishes bench/e2e/loadgen.py.
package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"sort"
	"strconv"
	"sync"
	"time"

	"github.com/sanchezner/inference-router/internal/contract"
)

func main() {
	if err := run(); err != nil {
		fmt.Fprintf(os.Stderr, "replay: %v\n", err)
		os.Exit(1)
	}
}

func run() error {
	tracePath := flag.String("trace", "", "JSONL trace from make_trace.py")
	url := flag.String("url", "", "completions URL")
	outPath := flag.String("out", "", "summary JSON")
	warmup := flag.Duration("warmup", time.Second, "arrivals before this offset are discarded")
	window := flag.Duration("window", 5*time.Second, "measurement window after warmup")
	ttftSLO := flag.Float64("ttft-slo-ms", 0, "TTFT SLO in milliseconds")
	e2eSLO := flag.Float64("e2e-slo-ms", 0, "end-to-end SLO in milliseconds")
	drain := flag.Duration("drain", 30*time.Second, "longest wait for in-flight requests after the last arrival")
	workers := flag.Int("workers", 0, "fleet size; missing workers count as zero when computing imbalance")
	flag.Parse()
	if *tracePath == "" || *url == "" || *outPath == "" {
		return fmt.Errorf("-trace, -url, and -out are required")
	}
	if *ttftSLO <= 0 || *e2eSLO <= 0 {
		return fmt.Errorf("SLO flags must be > 0")
	}
	rows, err := readTrace(*tracePath)
	if err != nil {
		return err
	}
	summary, err := replay(*url, rows, *warmup, *window, *drain, *ttftSLO, *e2eSLO, *workers)
	if err != nil {
		return err
	}
	raw, err := json.MarshalIndent(summary, "", "  ")
	if err != nil {
		return err
	}
	raw = append(raw, '\n')
	return os.WriteFile(*outPath, raw, 0o644)
}

type traceRow struct {
	T         float64 `json:"t"`
	ID        string  `json:"id"`
	Model     string  `json:"model"`
	Prompt    string  `json:"prompt"`
	MaxTokens int     `json:"max_tokens"`
	Stream    bool    `json:"stream"`
	Class     string  `json:"class"`
}

func readTrace(path string) ([]traceRow, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var rows []traceRow
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 0, 64*1024), 8<<20)
	for sc.Scan() {
		line := bytes.TrimSpace(sc.Bytes())
		if len(line) == 0 {
			continue
		}
		var row traceRow
		if err := json.Unmarshal(line, &row); err != nil {
			return nil, err
		}
		if row.ID == "" || row.Prompt == "" || row.MaxTokens < 1 {
			return nil, fmt.Errorf("trace row %q is incomplete", row.ID)
		}
		rows = append(rows, row)
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	if len(rows) == 0 {
		return nil, fmt.Errorf("trace is empty")
	}
	return rows, nil
}

type sample struct {
	id        string
	class     string
	kept      bool
	ok        bool
	shed      bool
	status    int
	routedTo  string
	ttftMs    float64
	e2eMs     float64
	itlMs     []float64
	cached    int
	promptTok int
	predicted int
	sawPrefix bool
	lagMs     float64
	finish    time.Time
}

type summary struct {
	Requests      int            `json:"requests"`
	Completed     int            `json:"completed"`
	Errors        int            `json:"errors"`
	Shed          int            `json:"shed"`
	SuccessRate   float64        `json:"success_rate"`
	ErrorRate     float64        `json:"error_rate"`
	ShedRate      float64        `json:"shed_rate"`
	OfferedPerS   float64        `json:"offered_per_s"`
	CompletedPerS float64        `json:"completed_per_s"`
	FinishPerS    float64        `json:"finish_per_s"`
	Goodput       float64        `json:"goodput"`
	TTFT          percentiles    `json:"ttft_ms"`
	ITL           percentiles    `json:"itl_ms"`
	E2E           percentiles    `json:"e2e_ms"`
	ImbalanceCV   float64        `json:"imbalance_cv"`
	CacheHitRate  float64        `json:"cache_hit_rate"`
	Prediction    prediction     `json:"prediction"`
	MaxLagMs      float64        `json:"max_lag_ms"`
	RoutedTo      map[string]int `json:"routed_to"`
	WindowS       float64        `json:"window_s"`
	WarmupS       float64        `json:"warmup_s"`
}

type percentiles struct {
	P50 float64 `json:"p50"`
	P95 float64 `json:"p95"`
	P99 float64 `json:"p99"`
	N   int     `json:"n"`
}

// request-level agreement between X-Prefix-Chunks and cached_tokens.
// A positive prediction is a hit when cached_tokens > 0, the same rule as the prefix index.
type prediction struct {
	Scored    bool    `json:"scored"`
	TP        int     `json:"tp"`
	FP        int     `json:"fp"`
	FN        int     `json:"fn"`
	Precision float64 `json:"precision"`
	Recall    float64 `json:"recall"`
}

func replay(url string, rows []traceRow, warmup, window, drain time.Duration, ttftSLO, e2eSLO float64, workers int) (summary, error) {
	client := &http.Client{Transport: &http.Transport{
		MaxIdleConns:        8192,
		MaxIdleConnsPerHost: 8192,
		IdleConnTimeout:     30 * time.Second,
		DisableCompression:  true,
	}}
	defer client.CloseIdleConnections()

	samples := make([]sample, len(rows))
	var wg sync.WaitGroup
	start := time.Now()
	warmupS := warmup.Seconds()
	windowEnd := warmupS + window.Seconds()

	for i, row := range rows {
		intended := start.Add(time.Duration(row.T * float64(time.Second)))
		if wait := time.Until(intended); wait > 0 {
			time.Sleep(wait)
		}
		lag := time.Since(intended)
		wg.Add(1)
		go func(i int, row traceRow, intended time.Time, lag time.Duration) {
			defer wg.Done()
			samples[i] = one(client, url, row, intended, lag, row.T >= warmupS && row.T < windowEnd)
		}(i, row, intended, lag)
	}

	done := make(chan struct{})
	go func() {
		wg.Wait()
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(drain):
		return summary{}, fmt.Errorf("drain timed out after %s", drain)
	}

	return summarize(samples, start, window.Seconds(), warmupS, ttftSLO, e2eSLO, workers), nil
}

func one(client *http.Client, url string, row traceRow, intended time.Time, lag time.Duration, kept bool) sample {
	out := sample{id: row.ID, class: row.Class, kept: kept, lagMs: float64(lag) / float64(time.Millisecond)}
	body, err := json.Marshal(map[string]any{
		"model": row.Model, "prompt": row.Prompt, "max_tokens": row.MaxTokens, "stream": true,
	})
	if err != nil {
		return out
	}
	ctx, cancel := context.WithTimeout(context.Background(), 120*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return out
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Request-Id", row.ID)
	resp, err := client.Do(req)
	if err != nil {
		out.status = 0
		return out
	}
	defer resp.Body.Close()
	out.status = resp.StatusCode
	out.routedTo = resp.Header.Get("X-Routed-To")
	if raw := resp.Header.Get("X-Prefix-Chunks"); raw != "" {
		n, err := strconv.Atoi(raw)
		if err == nil && n >= 0 {
			out.predicted = n
			out.sawPrefix = true
		}
	}
	if resp.StatusCode == http.StatusTooManyRequests || resp.StatusCode == http.StatusServiceUnavailable {
		out.shed = true
		_, _ = io.Copy(io.Discard, resp.Body)
		return out
	}
	if resp.StatusCode != http.StatusOK {
		_, _ = io.Copy(io.Discard, resp.Body)
		return out
	}

	r := bufio.NewReader(resp.Body)
	var stamps []time.Time
	for {
		ev, err := contract.ReadEvent(ctx, r)
		if err == io.EOF {
			break
		}
		if err != nil {
			return out
		}
		if ev.Kind == contract.KindError {
			return out
		}
		if ev.Kind == contract.KindChunk {
			now := time.Now()
			stamps = append(stamps, now)
			if len(stamps) == 1 {
				out.ttftMs = float64(now.Sub(intended)) / float64(time.Millisecond)
			}
			if ev.Chunk.Usage != nil {
				out.cached = ev.Chunk.Usage.PromptTokensDetails.CachedTokens
				out.promptTok = ev.Chunk.Usage.PromptTokens
			}
		}
	}
	if len(stamps) == 0 {
		return out
	}
	out.ok = true
	out.finish = stamps[len(stamps)-1]
	out.e2eMs = float64(stamps[len(stamps)-1].Sub(intended)) / float64(time.Millisecond)
	for i := 1; i < len(stamps); i++ {
		out.itlMs = append(out.itlMs, float64(stamps[i].Sub(stamps[i-1]))/float64(time.Millisecond))
	}
	return out
}

func summarize(samples []sample, start time.Time, windowS, warmupS, ttftSLO, e2eSLO float64, workers int) summary {
	var kept []sample
	windowStart := start.Add(time.Duration(warmupS * float64(time.Second)))
	windowStop := windowStart.Add(time.Duration(windowS * float64(time.Second)))
	finishedInWindow := 0
	for _, s := range samples {
		if s.ok && !s.finish.Before(windowStart) && s.finish.Before(windowStop) {
			finishedInWindow++
		}
		if s.kept {
			kept = append(kept, s)
		}
	}
	out := summary{
		Requests: len(kept),
		RoutedTo: map[string]int{},
		WindowS:  windowS,
		WarmupS:  warmupS,
	}
	var ttft, e2e, itl []float64
	var cached, promptTok int
	var tp, fp, fn, scored int
	var maxLag float64
	good := 0
	for _, s := range kept {
		if s.lagMs > maxLag {
			maxLag = s.lagMs
		}
		if s.routedTo != "" {
			out.RoutedTo[s.routedTo]++
		}
		if s.shed {
			out.Shed++
			out.Errors++
			continue
		}
		if s.ok {
			out.Completed++
			ttft = append(ttft, s.ttftMs)
			e2e = append(e2e, s.e2eMs)
			itl = append(itl, s.itlMs...)
			cached += s.cached
			promptTok += s.promptTok
			if s.sawPrefix {
				scored++
				switch {
				case s.predicted > 0 && s.cached > 0:
					tp++
				case s.predicted > 0:
					fp++
				case s.cached > 0:
					fn++
				}
			}
			if s.ttftMs <= ttftSLO && s.e2eMs <= e2eSLO {
				good++
			}
			continue
		}
		out.Errors++
	}
	for i := 0; i < workers; i++ {
		id := fmt.Sprintf("w%d", i)
		if _, ok := out.RoutedTo[id]; !ok {
			out.RoutedTo[id] = 0
		}
	}
	if out.Requests > 0 {
		out.SuccessRate = float64(out.Completed) / float64(out.Requests)
		out.ErrorRate = float64(out.Errors) / float64(out.Requests)
		out.ShedRate = float64(out.Shed) / float64(out.Requests)
		out.OfferedPerS = float64(out.Requests) / windowS
		out.CompletedPerS = float64(out.Completed) / windowS
		out.Goodput = float64(good) / windowS
	}
	if windowS > 0 {
		out.FinishPerS = float64(finishedInWindow) / windowS
	}
	out.TTFT = summarizePct(ttft)
	out.ITL = summarizePct(itl)
	out.E2E = summarizePct(e2e)
	out.ImbalanceCV = coeffVar(out.RoutedTo)
	if promptTok > 0 {
		out.CacheHitRate = float64(cached) / float64(promptTok)
	}
	if scored > 0 {
		out.Prediction = prediction{Scored: true, TP: tp, FP: fp, FN: fn}
		if tp+fp > 0 {
			out.Prediction.Precision = float64(tp) / float64(tp+fp)
		}
		if tp+fn > 0 {
			out.Prediction.Recall = float64(tp) / float64(tp+fn)
		}
	}
	out.MaxLagMs = maxLag
	return out
}

func summarizePct(samples []float64) percentiles {
	if len(samples) == 0 {
		return percentiles{}
	}
	cp := append([]float64(nil), samples...)
	sort.Float64s(cp)
	return percentiles{
		P50: percentile(cp, 0.50),
		P95: percentile(cp, 0.95),
		P99: percentile(cp, 0.99),
		N:   len(cp),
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

func coeffVar(counts map[string]int) float64 {
	if len(counts) == 0 {
		return 0
	}
	vals := make([]float64, 0, len(counts))
	var sum float64
	for _, n := range counts {
		vals = append(vals, float64(n))
		sum += float64(n)
	}
	mean := sum / float64(len(vals))
	if mean == 0 {
		return 0
	}
	var ss float64
	for _, v := range vals {
		d := v - mean
		ss += d * d
	}
	return math.Sqrt(ss/float64(len(vals))) / mean
}
