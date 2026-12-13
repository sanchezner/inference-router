package mockworker

import (
	"fmt"
	"math/rand/v2"
	"net/http"
	"slices"
	"time"

	"github.com/sanchezner/inference-router/internal/contract"
)

const TypeInternalError = "internal_error"

type request struct {
	id           string
	created      int64
	promptTokens int
	maxTokens    int
	blocks       int
	hashes       []uint64
	cached       int
	prefilled    bool
	generated    int
	failAt       int
	done         bool
	out          *stream
}

// what a request sees from one step
type event struct {
	text  string
	final bool
	usage contract.Usage
	err   *contract.ErrorInfo
}

type emission struct {
	req *request
	ev  event
}

type stepKind int

const (
	stepPrefill stepKind = iota
	stepDecode
)

type step struct {
	kind    stepKind
	dur     time.Duration
	members []*request
}

// worker's state
type sim struct {
	cfg        Config
	instanceID string
	readyAt    time.Time
	rng        *rand.Rand
	cache      *prefixCache
	blocksFree int
	waiting    []*request
	running    []*request
	byID       map[string]*request
	nextID     int
	counters   contract.Counters
	draining   bool
}

func newSim(cfg Config, instanceID string, readyAt time.Time) *sim {
	return &sim{
		cfg:        cfg,
		instanceID: instanceID,
		readyAt:    readyAt,
		rng:        rand.New(rand.NewPCG(cfg.Seed, cfg.Seed)),
		cache:      newPrefixCache(cfg.CacheBlocks),
		blocksFree: cfg.BlocksTotal,
		byID:       make(map[string]*request),
	}
}

func (s *sim) health(now time.Time) string {
	switch {
	case s.draining:
		return contract.HealthDraining
	case now.Before(s.readyAt):
		return contract.HealthStarting
	default:
		return contract.HealthOK
	}
}

func (s *sim) promptTokens(prompt string) int {
	return (len(prompt) + s.cfg.CharsPerToken - 1) / s.cfg.CharsPerToken
}

func (s *sim) submit(req contract.CompletionRequest, now time.Time) (*request, *contract.HTTPError) {
	if h := s.health(now); h != contract.HealthOK {
		return nil, &contract.HTTPError{
			Status:        http.StatusServiceUnavailable,
			Info:          contract.ErrorInfo{Type: contract.TypeUnavailable, Message: "worker is " + h},
			RetryAfter:    1,
			HasRetryAfter: true,
		}
	}
	pt := s.promptTokens(req.Prompt)
	blocks := (pt + req.MaxTokens + s.cfg.BlockSize - 1) / s.cfg.BlockSize
	if blocks > s.cfg.BlocksTotal {
		s.counters.RequestsRejected++
		return nil, &contract.HTTPError{
			Status: http.StatusRequestEntityTooLarge,
			Info: contract.ErrorInfo{
				Type:    contract.TypeRequestTooLarge,
				Message: fmt.Sprintf("needs %d blocks, pool holds %d", blocks, s.cfg.BlocksTotal),
			},
		}
	}
	if len(s.waiting) >= s.cfg.QueueCap {
		s.counters.RequestsRejected++
		return nil, &contract.HTTPError{
			Status:        http.StatusTooManyRequests,
			Info:          contract.ErrorInfo{Type: contract.TypeQueueFull, Message: "waiting queue is full"},
			RetryAfter:    1,
			HasRetryAfter: true,
		}
	}
	s.nextID++
	r := &request{
		id:           fmt.Sprintf("cmpl-%d", s.nextID),
		created:      now.Unix(),
		promptTokens: pt,
		maxTokens:    req.MaxTokens,
		blocks:       blocks,
		hashes:       blockHashes(req.Prompt, s.cfg.BlockSize*s.cfg.CharsPerToken),
		failAt:       -1,
		out:          newStream(),
	}
	if s.cfg.ErrorRate > 0 && s.rng.Float64() < s.cfg.ErrorRate {
		r.failAt = s.rng.IntN(req.MaxTokens)
	}
	s.waiting = append(s.waiting, r)
	s.byID[r.id] = r
	return r, nil
}

func (s *sim) cancel(id string) {
	r, ok := s.byID[id]
	if !ok {
		return
	}
	s.counters.RequestsAborted++
	s.retire(r)
}

func (s *sim) retire(r *request) {
	r.done = true
	delete(s.byID, r.id)
	if i := slices.Index(s.waiting, r); i >= 0 {
		s.waiting = slices.Delete(s.waiting, i, i+1)
		return
	}
	if i := slices.Index(s.running, r); i >= 0 {
		s.running = slices.Delete(s.running, i, i+1)
		s.blocksFree += r.blocks
	}
}

func (s *sim) plan() (step, bool) {
	var admitted []*request
	for len(s.waiting) > 0 && len(s.running) < s.cfg.MaxBatch && s.waiting[0].blocks <= s.blocksFree {
		r := s.waiting[0]
		s.waiting = s.waiting[1:]
		s.blocksFree -= r.blocks
		s.running = append(s.running, r)
		s.lookup(r)
		admitted = append(admitted, r)
	}
	if len(admitted) > 0 {
		uncached := 0
		for _, r := range admitted {
			uncached += r.promptTokens - r.cached
		}
		return step{
			kind:    stepPrefill,
			dur:     time.Duration(uncached) * s.cfg.PrefillPerUncachedToken,
			members: admitted,
		}, true
	}
	if len(s.running) > 0 {
		return step{
			kind:    stepDecode,
			dur:     s.cfg.DecodeBase + time.Duration(len(s.running))*s.cfg.DecodePerRunningSeq,
			members: slices.Clone(s.running),
		}, true
	}
	return step{}, false
}

func (s *sim) lookup(r *request) {
	usable := 0
	if r.promptTokens > 0 {
		usable = min(len(r.hashes), (r.promptTokens-1)/s.cfg.BlockSize)
	}
	r.cached = s.cache.match(r.hashes[:usable]) * s.cfg.BlockSize
	s.counters.PrefixCacheQueryTokens += r.promptTokens
	s.counters.PrefixCacheHitTokens += r.cached
}

func (s *sim) finish(st step) []emission {
	var out []emission
	for _, r := range st.members {
		if r.done {
			continue
		}
		if st.kind == stepPrefill {
			r.prefilled = true
			s.cache.insert(r.hashes)
		}
		if r.generated == r.failAt {
			s.counters.RequestsAborted++
			s.retire(r)
			out = append(out, emission{r, event{err: &contract.ErrorInfo{
				Type:    TypeInternalError,
				Message: "injected failure",
			}}})
			continue
		}
		r.generated++
		s.counters.TokensGenerated++
		ev := event{text: s.token()}
		if r.generated == r.maxTokens {
			ev.final = true
			ev.usage = contract.Usage{
				PromptTokens:        r.promptTokens,
				CompletionTokens:    r.generated,
				PromptTokensDetails: contract.PromptTokensDetails{CachedTokens: r.cached},
			}
			s.counters.RequestsFinished++
			s.retire(r)
		}
		out = append(out, emission{r, ev})
	}
	return out
}

func (s *sim) token() string {
	b := make([]byte, s.cfg.CharsPerToken)
	b[0] = ' '
	if len(b) == 1 {
		b[0] = byte('a' + s.rng.IntN(26))
	}
	for i := 1; i < len(b); i++ {
		b[i] = byte('a' + s.rng.IntN(26))
	}
	return string(b)
}

func (s *sim) idle() bool { return len(s.waiting) == 0 && len(s.running) == 0 }

func (s *sim) stats() contract.Stats {
	pending := 0
	for _, r := range s.waiting {
		pending += r.promptTokens
	}
	for _, r := range s.running {
		if !r.prefilled {
			pending += r.promptTokens - r.cached
		}
	}
	return contract.Stats{
		ContractVersion:      contract.Version,
		InstanceID:           s.instanceID,
		ModelID:              s.cfg.ModelID,
		Dtype:                "fp32",
		Device:               "mock",
		BlockSize:            s.cfg.BlockSize,
		BlocksTotal:          s.cfg.BlocksTotal,
		BlocksFree:           s.blocksFree,
		RequestsWaiting:      len(s.waiting),
		RequestsRunning:      len(s.running),
		PendingPrefillTokens: pending,
		Counters:             s.counters,
	}
}
