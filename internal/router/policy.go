package router

import (
	"fmt"
	"math/rand/v2"
	"sync"
	"time"
)

const (
	PolicyLeastInflight  = "leastinflight"
	PolicyLeastLoad      = "leastload"
	PolicyP2C            = "p2c"
	PolicyConsistentHash = "consistenthash"
	PolicyPrefixAware    = "prefixaware"
)

// what a policy may see; no I/O and doesnt look at router state
type Snapshot struct {
	ID             string
	Eligible       bool
	Inflight       int
	Queue          int
	PendingPrefill int
	BlockPressure  float64
	StatsOK        bool
	PrefixChunks   int           // longest live match for this worker
	Wait           time.Duration // estimated queueing delay; 0 when unknown
}

// what the router learned from the request body
type Features struct {
	HasText bool
	HashKey uint64
}

// turns a snapshot into a score where lower is quieter
type LoadWeights struct {
	Queue    float64
	Prefill  float64
	Pressure float64
}

func defaultLoadWeights() LoadWeights {
	return LoadWeights{Queue: 1, Prefill: 0.001, Pressure: 10}
}

func knownPolicy(name string) bool {
	switch name {
	case PolicyRoundRobin, PolicyLeastInflight, PolicyLeastLoad, PolicyP2C, PolicyConsistentHash, PolicyPrefixAware:
		return true
	default:
		return false
	}
}

func policyNames() string {
	return fmt.Sprintf("%q, %q, %q, %q, %q, %q",
		PolicyRoundRobin, PolicyLeastInflight, PolicyLeastLoad, PolicyP2C, PolicyConsistentHash, PolicyPrefixAware)
}

type policy interface {
	choose(snaps []Snapshot, feat Features) (int, bool)
	reason() string
}

func newPolicy(name string, n int, weights LoadWeights, prefix Prefix, seed uint64) (policy, error) {
	switch name {
	case PolicyRoundRobin:
		return &roundRobinPolicy{rr: newRoundRobin(n)}, nil
	case PolicyLeastInflight:
		return leastInflightPolicy{}, nil
	case PolicyLeastLoad:
		return leastLoadPolicy{weights: weights}, nil
	case PolicyP2C:
		return &p2cPolicy{weights: weights, rng: rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))}, nil
	case PolicyConsistentHash:
		return consistentHashPolicy{weights: weights}, nil
	case PolicyPrefixAware:
		return prefixAwarePolicy{weights: weights, minMatch: prefix.MinMatch, slack: prefix.AffinitySlack}, nil
	default:
		return nil, fmt.Errorf("policy must be one of %s", policyNames())
	}
}

type roundRobinPolicy struct {
	rr *roundRobin
}

func (p *roundRobinPolicy) reason() string { return PolicyRoundRobin }

func (p *roundRobinPolicy) choose(snaps []Snapshot, _ Features) (int, bool) {
	n := len(snaps)
	for range n {
		i := p.rr.pick()
		if snaps[i].Eligible {
			return i, true
		}
	}
	return 0, false
}

type leastInflightPolicy struct{}

func (leastInflightPolicy) reason() string { return PolicyLeastInflight }

func (leastInflightPolicy) choose(snaps []Snapshot, _ Features) (int, bool) {
	return pickBest(snaps, func(s Snapshot) float64 { return float64(s.Inflight) })
}

type leastLoadPolicy struct {
	weights LoadWeights
}

func (p leastLoadPolicy) reason() string { return PolicyLeastLoad }

func (p leastLoadPolicy) choose(snaps []Snapshot, _ Features) (int, bool) {
	return pickBest(snaps, func(s Snapshot) float64 { return loadScore(s, p.weights) })
}

type p2cPolicy struct {
	weights LoadWeights
	mu      sync.Mutex
	rng     *rand.Rand
}

func (p *p2cPolicy) reason() string { return PolicyP2C }

func (p *p2cPolicy) choose(snaps []Snapshot, _ Features) (int, bool) {
	var eligible []int
	for i, s := range snaps {
		if s.Eligible {
			eligible = append(eligible, i)
		}
	}
	switch len(eligible) {
	case 0:
		return 0, false
	case 1:
		return eligible[0], true
	}
	p.mu.Lock()
	a := p.rng.IntN(len(eligible))
	b := p.rng.IntN(len(eligible) - 1)
	p.mu.Unlock()
	if b >= a {
		b++
	}
	i, j := eligible[a], eligible[b]
	if loadScore(snaps[j], p.weights) < loadScore(snaps[i], p.weights) {
		return j, true
	}
	return i, true
}

func loadScore(s Snapshot, w LoadWeights) float64 {
	queue := float64(s.Queue)
	if !s.StatsOK {
		queue = float64(s.Inflight)
	}
	return w.Queue*queue + w.Prefill*float64(s.PendingPrefill) + w.Pressure*s.BlockPressure
}

func pickBest(snaps []Snapshot, score func(Snapshot) float64) (int, bool) {
	best := -1
	var bestScore float64
	for i, s := range snaps {
		if !s.Eligible {
			continue
		}
		sc := score(s)
		if best < 0 || sc < bestScore {
			best = i
			bestScore = sc
		}
	}
	if best < 0 {
		return 0, false
	}
	return best, true
}

// reference scan that load policies must match; take lowest score, ties broken by file order
func naiveLeast(snaps []Snapshot, score func(Snapshot) float64) (int, bool) {
	return pickBest(snaps, score)
}
