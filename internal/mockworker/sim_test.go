package mockworker

import (
	"math/rand/v2"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/sanchezner/inference-router/internal/contract"
)

var epoch = time.Unix(1_700_000_000, 0)

func smallConfig() Config {
	c := DefaultConfig()
	c.BlockSize = 4
	c.BlocksTotal = 64
	c.CacheBlocks = 64
	c.MaxBatch = 8
	c.QueueCap = 8
	c.PrefillPerUncachedToken = time.Millisecond
	c.DecodeBase = 10 * time.Millisecond
	c.DecodePerRunningSeq = time.Millisecond
	return c
}

func newTestSim(cfg Config) *sim { return newSim(cfg, "test", epoch) }

func mustSubmit(t *testing.T, s *sim, prompt string, maxTokens int) *request {
	t.Helper()
	r, rej := s.submit(contract.CompletionRequest{Model: s.cfg.ModelID, Prompt: prompt, MaxTokens: maxTokens}, epoch)
	if rej != nil {
		t.Fatalf("submit rejected: %d %s", rej.Status, rej.Info.Message)
	}
	return r
}

func runStep(t *testing.T, s *sim) (step, []emission) {
	t.Helper()
	st, ok := s.plan()
	if !ok {
		t.Fatal("plan found nothing to do")
	}
	return st, s.finish(st)
}

// steps until r finishes and returns everything r emitted
func drain(t *testing.T, s *sim, r *request) []event {
	t.Helper()
	var evs []event
	for range 10_000 {
		_, ems := runStep(t, s)
		for _, e := range ems {
			if e.req == r {
				evs = append(evs, e.ev)
			}
		}
		if r.done {
			return evs
		}
	}
	t.Fatal("request never finished")
	return nil
}

func checkBlocks(t *testing.T, s *sim) {
	t.Helper()
	held := 0
	for _, r := range s.running {
		held += r.blocks
	}
	if s.blocksFree+held != s.cfg.BlocksTotal {
		t.Fatalf("blocks_free %d + held %d != total %d", s.blocksFree, held, s.cfg.BlocksTotal)
	}
	if err := s.stats().Validate(); err != nil {
		t.Fatalf("stats: %v", err)
	}
}

func TestSubmitRejectsRequestThatCanNeverFit(t *testing.T) {
	cfg := smallConfig()
	cfg.BlocksTotal = 4 // 16 tokens
	s := newTestSim(cfg)
	_, rej := s.submit(contract.CompletionRequest{Model: "mock", Prompt: "12345678", MaxTokens: 15}, epoch)
	if rej == nil || rej.Status != http.StatusRequestEntityTooLarge {
		t.Fatalf("got %+v, want 413", rej)
	}
	if err := rej.Validate(); err != nil {
		t.Fatalf("413 breaks the contract: %v", err)
	}
	if got := s.stats().Counters.RequestsRejected; got != 1 {
		t.Fatalf("requests_rejected = %d, want 1", got)
	}
	mustSubmit(t, s, "12345678", 14)
}

func TestSubmitRejectsWhenQueueFull(t *testing.T) {
	cfg := smallConfig()
	cfg.QueueCap = 2
	s := newTestSim(cfg)
	mustSubmit(t, s, "a", 1)
	mustSubmit(t, s, "b", 1)
	_, rej := s.submit(contract.CompletionRequest{Model: "mock", Prompt: "c", MaxTokens: 1}, epoch)
	if rej == nil || rej.Status != http.StatusTooManyRequests {
		t.Fatalf("got %+v, want 429", rej)
	}
	if err := rej.Validate(); err != nil {
		t.Fatalf("429 breaks the contract: %v", err)
	}
}

func TestSubmitWhileStartingOrDraining(t *testing.T) {
	s := newSim(smallConfig(), "test", epoch.Add(time.Second))
	_, rej := s.submit(contract.CompletionRequest{Model: "mock", Prompt: "a", MaxTokens: 1}, epoch)
	if rej == nil || rej.Status != http.StatusServiceUnavailable || rej.Validate() != nil {
		t.Fatalf("starting: got %+v, want a valid 503", rej)
	}
	if got := s.health(epoch.Add(time.Second)); got != contract.HealthOK {
		t.Fatalf("health after startup = %s", got)
	}
	s.draining = true
	_, rej = s.submit(contract.CompletionRequest{Model: "mock", Prompt: "a", MaxTokens: 1}, epoch.Add(time.Hour))
	if rej == nil || rej.Status != http.StatusServiceUnavailable {
		t.Fatalf("draining: got %+v, want 503", rej)
	}
}

func TestReserveMaxMakesRequestsWaitNotCrash(t *testing.T) {
	cfg := smallConfig()
	cfg.BlocksTotal = 8
	s := newTestSim(cfg)
	a := mustSubmit(t, s, "aaaa", 19) // 20 tokens, 5 blocks
	b := mustSubmit(t, s, "bbbb", 19)

	st, _ := runStep(t, s)
	if len(st.members) != 1 || st.members[0] != a {
		t.Fatal("both requests admitted into a pool that holds one")
	}
	if s.blocksFree != 3 || len(s.waiting) != 1 {
		t.Fatalf("blocks_free = %d waiting = %d, want 3 and 1", s.blocksFree, len(s.waiting))
	}
	drain(t, s, a)
	if b.generated != 0 {
		t.Fatal("b ran before a freed its blocks")
	}
	drain(t, s, b)
	if !s.stats().Idle() {
		t.Fatalf("not idle: %+v", s.stats())
	}
}

func TestPrefillBlocksTheRunningBatch(t *testing.T) {
	s := newTestSim(smallConfig())
	a := mustSubmit(t, s, "aaaa", 10)
	runStep(t, s)
	b := mustSubmit(t, s, strings.Repeat("b", 40), 10) // 10 uncached tokens

	st, ems := runStep(t, s)
	if st.kind != stepPrefill || st.dur != 10*time.Millisecond {
		t.Fatalf("got kind %d dur %s, want prefill of 10ms", st.kind, st.dur)
	}
	if len(ems) != 1 || ems[0].req != b {
		t.Fatal("running request emitted during another request's prefill")
	}
	st, ems = runStep(t, s)
	if st.kind != stepDecode || st.dur != 12*time.Millisecond || len(ems) != 2 {
		t.Fatalf("got kind %d dur %s emissions %d, want decode of 12ms for 2", st.kind, st.dur, len(ems))
	}
	if a.generated != 2 || b.generated != 2 {
		t.Fatalf("generated a=%d b=%d, want 2 and 2", a.generated, b.generated)
	}
}

func TestEmissionsFormAValidCompletion(t *testing.T) {
	s := newTestSim(smallConfig())
	r := mustSubmit(t, s, "hello world", 5)
	evs := drain(t, s, r)
	if len(evs) != 5 {
		t.Fatalf("%d events, want 5", len(evs))
	}
	req := contract.CompletionRequest{Model: "mock"}
	for i, ev := range evs {
		if ev.final != (i == 4) || ev.err != nil {
			t.Fatalf("event %d: final=%v err=%v", i, ev.final, ev.err)
		}
		if len(ev.text) != s.cfg.CharsPerToken {
			t.Fatalf("event %d text %q, want %d chars", i, ev.text, s.cfg.CharsPerToken)
		}
		if _, err := chunk(req, r, ev).MarshalSSE(); err != nil {
			t.Fatalf("event %d breaks the contract: %v", i, err)
		}
	}
	u := evs[4].usage
	if u.PromptTokens != 3 || u.CompletionTokens != 5 {
		t.Fatalf("usage = %+v, want 3 prompt and 5 completion", u)
	}
}

func TestCachedTokensFromRepeatedPrefix(t *testing.T) {
	cases := []struct {
		name   string
		prompt string
		want   int
	}{
		{"partial last block", strings.Repeat("p", 40), 8},
		{"block aligned", strings.Repeat("q", 32), 4},
		{"shorter than a block", "abc", 0},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			s := newTestSim(smallConfig())
			first := mustSubmit(t, s, tc.prompt, 1)
			drain(t, s, first)
			if first.cached != 0 {
				t.Fatalf("cold request cached %d", first.cached)
			}
			second := mustSubmit(t, s, tc.prompt, 1)
			evs := drain(t, s, second)
			if got := evs[0].usage.PromptTokensDetails.CachedTokens; got != tc.want {
				t.Fatalf("cached_tokens = %d, want %d", got, tc.want)
			}
			c := s.stats().Counters
			if c.PrefixCacheHitTokens != tc.want || c.PrefixCacheQueryTokens != 2*first.promptTokens {
				t.Fatalf("counters = %+v", c)
			}
		})
	}
}

func TestCacheOffNeverHits(t *testing.T) {
	cfg := smallConfig()
	cfg.CacheBlocks = 0
	s := newTestSim(cfg)
	p := strings.Repeat("p", 40)
	drain(t, s, mustSubmit(t, s, p, 1))
	if evs := drain(t, s, mustSubmit(t, s, p, 1)); evs[0].usage.PromptTokensDetails.CachedTokens != 0 {
		t.Fatal("cache hit with the cache off")
	}
}

func TestInjectedFailureFreesBlocks(t *testing.T) {
	cfg := smallConfig()
	cfg.ErrorRate = 1
	s := newTestSim(cfg)
	r := mustSubmit(t, s, "aaaa", 20)
	evs := drain(t, s, r)
	last := evs[len(evs)-1]
	if last.err == nil || last.err.Type != TypeInternalError {
		t.Fatalf("last event %+v, want an injected error", last)
	}
	if len(evs)-1 != r.failAt {
		t.Fatalf("%d tokens before the error, want %d", len(evs)-1, r.failAt)
	}
	st := s.stats()
	if !st.Idle() || st.Counters.RequestsAborted != 1 {
		t.Fatalf("after failure: %+v", st)
	}
}

func TestSameSeedSameText(t *testing.T) {
	text := func() string {
		s := newTestSim(smallConfig())
		var b strings.Builder
		for _, ev := range drain(t, s, mustSubmit(t, s, "x", 20)) {
			b.WriteString(ev.text)
		}
		return b.String()
	}
	if a, b := text(), text(); a != b {
		t.Fatalf("same seed gave %q and %q", a, b)
	}
}

func TestCancelHeavyNeverLeaksBlocks(t *testing.T) {
	cfg := smallConfig()
	cfg.ErrorRate = 0.1
	s := newTestSim(cfg)
	rng := rand.New(rand.NewPCG(11, 11))
	var ids []string
	cancelled := map[*request]bool{}

	for range 20_000 {
		switch op := rng.IntN(10); {
		case op < 4:
			req := contract.CompletionRequest{
				Model:     "mock",
				Prompt:    strings.Repeat("z", rng.IntN(60)),
				MaxTokens: 1 + rng.IntN(60),
			}
			if r, rej := s.submit(req, epoch); rej == nil {
				ids = append(ids, r.id)
			}
		case op < 6 && len(ids) > 0:
			s.cancel(ids[rng.IntN(len(ids))])
		default:
			st, ok := s.plan()
			if !ok {
				continue
			}
			if len(st.members) > 0 && rng.IntN(3) == 0 {
				victim := st.members[rng.IntN(len(st.members))]
				if !victim.done {
					s.cancel(victim.id)
					cancelled[victim] = true
				}
			}
			for _, e := range s.finish(st) {
				if cancelled[e.req] {
					t.Fatalf("%s emitted after it was cancelled mid-step", e.req.id)
				}
			}
		}
		checkBlocks(t, s)
	}
	for _, id := range ids {
		s.cancel(id)
	}
	if st := s.stats(); !st.Idle() {
		t.Fatalf("not idle after cancelling everything: %+v", st)
	}
}
