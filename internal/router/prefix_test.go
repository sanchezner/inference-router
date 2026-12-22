package router

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math/rand/v2"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/sanchezner/inference-router/internal/contract"
	"github.com/sanchezner/inference-router/internal/prefixindex"
)

func TestPrefixAwareMatchesNaiveRule(t *testing.T) {
	rng := rand.New(rand.NewPCG(9, 10))
	weights := defaultLoadWeights()
	const minMatch = 2
	const slack = 1.5
	p := prefixAwarePolicy{weights: weights, minMatch: minMatch, slack: slack}
	for range 200 {
		snaps := randomSnaps(rng, 5)
		for i := range snaps {
			snaps[i].PrefixChunks = rng.IntN(8)
		}
		got, ok := p.choose(snaps, Features{})
		want, wantOK := naivePrefix(snaps, minMatch, slack, weights)
		if ok != wantOK || got != want {
			t.Fatalf("choose = %d,%v want %d,%v snaps=%+v", got, ok, want, wantOK, snaps)
		}
		if ok && !snaps[got].Eligible {
			t.Fatalf("chose ineligible %+v", snaps[got])
		}
	}
}

func TestPrefixSlackZeroStaysWithTheQuietWorker(t *testing.T) {
	snaps := []Snapshot{
		{ID: "hot", Eligible: true, Queue: 5, StatsOK: true, PrefixChunks: 8},
		{ID: "cold", Eligible: true, Queue: 0, StatsOK: true, PrefixChunks: 0},
	}
	p := prefixAwarePolicy{weights: defaultLoadWeights(), minMatch: 1, slack: 0}
	i, ok := p.choose(snaps, Features{})
	if !ok || snaps[i].ID != "cold" {
		t.Fatalf("chose %d,%v", i, ok)
	}
}

func TestPrefixSlackFollowsTheLongerMatch(t *testing.T) {
	snaps := []Snapshot{
		{ID: "short", Eligible: true, Queue: 0, StatsOK: true, PrefixChunks: 1},
		{ID: "long", Eligible: true, Queue: 2, StatsOK: true, PrefixChunks: 6},
	}
	p := prefixAwarePolicy{weights: defaultLoadWeights(), minMatch: 1, slack: 100}
	i, ok := p.choose(snaps, Features{})
	if !ok || snaps[i].ID != "long" {
		t.Fatalf("chose %d,%v", i, ok)
	}
}

func TestConsistentHashMatchesRendezvous(t *testing.T) {
	rng := rand.New(rand.NewPCG(13, 14))
	weights := defaultLoadWeights()
	p := consistentHashPolicy{weights: weights}
	for range 100 {
		snaps := randomSnaps(rng, 5)
		feat := Features{HasText: true, HashKey: rng.Uint64()}
		got, ok := p.choose(snaps, feat)
		want, wantOK := naiveRendezvous(snaps, feat.HashKey)
		if ok != wantOK || got != want {
			t.Fatalf("choose = %d,%v want %d,%v", got, ok, want, wantOK)
		}
		// knocking out a loser does not move the winner
		if !ok {
			continue
		}
		for j := range snaps {
			if j == got {
				continue
			}
			down := append([]Snapshot(nil), snaps...)
			down[j].Eligible = false
			again, againOK := p.choose(down, feat)
			if !againOK || again != got {
				t.Fatalf("ejecting %s moved the choice from %d to %d", snaps[j].ID, got, again)
			}
		}
	}
	plain := randomSnaps(rng, 4)
	load := leastLoadPolicy{weights: weights}
	got, ok := p.choose(plain, Features{})
	want, wantOK := load.choose(plain, Features{})
	if ok != wantOK || got != want {
		t.Fatalf("no-text fallback = %d,%v want %d,%v", got, ok, want, wantOK)
	}
}

func TestUsageParsersReadCachedTokens(t *testing.T) {
	chunk := contract.Chunk{
		ID:           "cmpl-1",
		Object:       contract.ObjectTextCompletion,
		Created:      1,
		Model:        "mock",
		Text:         " tok",
		FinishReason: contract.FinishLength,
		Usage: &contract.Usage{
			PromptTokens:        4,
			CompletionTokens:    1,
			PromptTokensDetails: contract.PromptTokensDetails{CachedTokens: 3},
		},
	}
	frame, err := chunk.MarshalSSE()
	if err != nil {
		t.Fatal(err)
	}
	if got := usageFromFrame(frame).PromptTokensDetails.CachedTokens; got != 3 {
		t.Fatalf("frame cached = %d", got)
	}
	body, err := chunk.MarshalBody()
	if err != nil {
		t.Fatal(err)
	}
	if got := usageFromBody(body).PromptTokensDetails.CachedTokens; got != 3 {
		t.Fatalf("body cached = %d", got)
	}
	if usageFromFrame([]byte("data: [DONE]\n\n")) != nil {
		t.Fatal("done frame had usage")
	}
}

func TestPrefixDefaultsAndPolicyName(t *testing.T) {
	cfg, err := Parse([]byte(doc(validWorkers, validTimeouts, validHealth, `"policy":"prefixaware"`)))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Prefix != defaultPrefix() {
		t.Fatalf("prefix = %+v", cfg.Prefix)
	}
	cfg, err = Parse([]byte(doc(validWorkers, validTimeouts, validHealth, `"policy":"consistenthash"`, `"prefix":{"chunk_chars":32,"min_match":2,"affinity_slack":0,"ttl":"1m","hash_chars":16,"max_nodes":4}`)))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Prefix.ChunkChars != 32 || cfg.Prefix.MinMatch != 2 || cfg.Prefix.AffinitySlack != 0 || cfg.Prefix.TTL != time.Minute || cfg.Prefix.HashChars != 16 || cfg.Prefix.MaxNodes != 4 {
		t.Fatalf("prefix = %+v", cfg.Prefix)
	}
}

func TestPrefixAwareKeepsAKnownPromptOnTheBusierWorker(t *testing.T) {
	a := startWorker(t, testWorkerConfig(), nil)
	b := startWorker(t, testWorkerConfig(), nil)
	cfg := configPolicy(t, PolicyPrefixAware, a.srv.URL, b.srv.URL)
	cfg.Prefix.ChunkChars = 8
	cfg.Prefix.MinMatch = 1
	cfg.Prefix.AffinitySlack = 1e6
	s := mustServer(t, cfg)
	rt := httptest.NewServer(s.Handler())
	t.Cleanup(rt.Close)

	hold := func(prompt, want string) {
		t.Helper()
		resp := holdPrompt(t, rt.URL, prompt)
		t.Cleanup(func() { resp.Body.Close() })
		if got := resp.Header.Get("X-Routed-To"); got != want {
			t.Fatalf("prompt %q routed to %s, want %s", prompt[:1], got, want)
		}
		if got := resp.Header.Get("X-Routing-Reason"); got != PolicyPrefixAware {
			t.Fatalf("reason = %q", got)
		}
	}
	hold(strings.Repeat("a", 32), "w0")
	hold(strings.Repeat("b", 32), "w1")
	hold(strings.Repeat("c", 32), "w0")
	hold(strings.Repeat("a", 32), "w0")
	hold(strings.Repeat("d", 32), "w1")
}

func TestPrefixFeedbackSeesCachedTokens(t *testing.T) {
	lw := startWorker(t, testWorkerConfig(), nil)
	cfg := configPolicy(t, PolicyPrefixAware, lw.srv.URL)
	cfg.Prefix.ChunkChars = 64
	s := mustServer(t, cfg)
	rt := httptest.NewServer(s.Handler())
	t.Cleanup(rt.Close)

	prompt := strings.Repeat("ab", 128)
	body := promptBody(t, prompt, true)
	first, firstChunks := completeStream(t, lw, rt.URL, body)
	if got := cachedTokens(first); got != 0 {
		t.Fatalf("first cached_tokens = %d", got)
	}
	if firstChunks != "0" {
		t.Fatalf("first X-Prefix-Chunks = %q", firstChunks)
	}
	second, secondChunks := completeStream(t, lw, rt.URL, body)
	if got := cachedTokens(second); got == 0 {
		t.Fatal("repeat missed the mock cache")
	}
	n, err := strconv.Atoi(secondChunks)
	if err != nil || n < 1 {
		t.Fatalf("second X-Prefix-Chunks = %q", secondChunks)
	}
	if got := s.prefix.Precision("w0"); got.TP < 1 {
		t.Fatalf("precision = %+v", got)
	}
	if s.prefix.Lookup(prefixindex.NormalizeCompletion(prompt), time.Now())["w0"] < 1 {
		t.Fatal("index lost the prompt it had just routed")
	}
}

func TestInstanceChangeDropsPrefixEntries(t *testing.T) {
	var inst atomic.Value
	inst.Store("inst-1")
	seen := make(chan string, 8)
	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/health":
			body, err := (contract.Health{Status: contract.HealthOK}).Marshal()
			if err != nil {
				http.Error(w, err.Error(), http.StatusInternalServerError)
				return
			}
			_, _ = w.Write(body)
		case "/stats":
			id := inst.Load().(string)
			seen <- id
			st := contract.Stats{
				ContractVersion: contract.Version,
				InstanceID:      id,
				ModelID:         "mock",
				Dtype:           "fp32",
				Device:          "cpu",
				BlockSize:       16,
				BlocksTotal:     4,
				BlocksFree:      4,
			}
			body, err := st.Marshal()
			if err != nil {
				http.Error(w, err.Error(), http.StatusInternalServerError)
				return
			}
			_, _ = w.Write(body)
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(worker.Close)

	cfg := configPolicy(t, PolicyPrefixAware, worker.URL)
	s := mustServer(t, cfg)
	now := time.Now()
	text := strings.Repeat("p", 64)
	s.prefix.Note("w0", text, now)
	if s.prefix.Lookup(text, now)["w0"] == 0 {
		t.Fatal("seed note did not match")
	}
	restarted := make(chan struct{})
	s.stats.onRestart = func(i int) {
		s.prefix.Drop(s.cfg.Workers[i].ID)
		select {
		case <-restarted:
		default:
			close(restarted)
		}
	}
	s.Start()
	t.Cleanup(s.Close)

	deadline := time.After(2 * time.Second)
	flipped := false
	for !flipped {
		select {
		case id := <-seen:
			if id == "inst-1" {
				inst.Store("inst-2")
				flipped = true
			}
		case <-deadline:
			t.Fatal("stats poll did not run")
		}
	}
	if s.prefix.Lookup(text, time.Now())["w0"] == 0 {
		t.Fatal("first poll dropped the prefix")
	}
	select {
	case <-restarted:
	case <-time.After(2 * time.Second):
		t.Fatal("instance change did not drop the worker")
	}
	if _, ok := s.prefix.Lookup(text, time.Now())["w0"]; ok {
		t.Fatal("prefix survived a new instance id")
	}
}

func naivePrefix(snaps []Snapshot, minMatch int, slack float64, w LoadWeights) (int, bool) {
	bestLoad, ok := quietest(snaps, w)
	if !ok {
		return 0, false
	}
	best := -1
	bestChunks := 0
	bestScore := 0.0
	for i, s := range snaps {
		if !s.Eligible || s.PrefixChunks < minMatch {
			continue
		}
		score := loadScore(s, w)
		if score > bestLoad+slack {
			continue
		}
		if best < 0 || s.PrefixChunks > bestChunks || (s.PrefixChunks == bestChunks && score < bestScore) {
			best = i
			bestChunks = s.PrefixChunks
			bestScore = score
		}
	}
	if best < 0 {
		return pickBest(snaps, func(s Snapshot) float64 { return loadScore(s, w) })
	}
	return best, true
}

func naiveRendezvous(snaps []Snapshot, key uint64) (int, bool) {
	best := -1
	var bestScore uint64
	for i, s := range snaps {
		if !s.Eligible {
			continue
		}
		score := rendezvous(key, s.ID)
		if best < 0 || score > bestScore {
			best = i
			bestScore = score
		}
	}
	if best < 0 {
		return 0, false
	}
	return best, true
}

func holdPrompt(t *testing.T, base, prompt string) *http.Response {
	t.Helper()
	req, err := http.NewRequest(http.MethodPost, base+"/v1/completions", strings.NewReader(promptBody(t, prompt, true)))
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
		t.Fatalf("status %d body %s", resp.StatusCode, b)
	}
	return resp
}

func promptBody(t *testing.T, prompt string, stream bool) string {
	t.Helper()
	b, err := json.Marshal(map[string]any{
		"model": "mock", "prompt": prompt, "max_tokens": 1, "stream": stream,
	})
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func completeStream(t *testing.T, lw *liveWorker, base, body string) ([]contract.Event, string) {
	t.Helper()
	type result struct {
		raw    []byte
		chunks string
		err    error
	}
	ch := make(chan result, 1)
	go func() {
		resp, err := post(base+"/v1/completions", body, nil)
		if err != nil {
			ch <- result{err: err}
			return
		}
		defer resp.Body.Close()
		chunks := resp.Header.Get("X-Prefix-Chunks")
		raw, err := io.ReadAll(resp.Body)
		if err == nil && resp.StatusCode != http.StatusOK {
			err = fmt.Errorf("status %d %s", resp.StatusCode, raw)
		}
		ch <- result{raw: raw, chunks: chunks, err: err}
	}()
	deadline := time.Now().Add(5 * time.Second)
	for {
		select {
		case r := <-ch:
			if r.err != nil {
				t.Fatal(r.err)
			}
			return parseEvents(t, r.raw), r.chunks
		default:
		}
		if time.Now().After(deadline) {
			t.Fatal("completion did not finish")
		}
		ctx, cancel := context.WithTimeout(context.Background(), 20*time.Millisecond)
		err := lw.clk.BlockUntil(ctx, 1)
		cancel()
		if err == nil {
			lw.clk.Advance(time.Hour)
		}
	}
}

func cachedTokens(evs []contract.Event) int {
	for i := len(evs) - 1; i >= 0; i-- {
		if evs[i].Kind == contract.KindChunk && evs[i].Chunk.Usage != nil {
			return evs[i].Chunk.Usage.PromptTokensDetails.CachedTokens
		}
	}
	return -1
}
