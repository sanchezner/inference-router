package router

import (
	"math/rand/v2"
	"testing"
)

func TestLeastInflightMatchesNaiveScan(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	p := leastInflightPolicy{}
	for range 200 {
		snaps := randomSnaps(rng, 6)
		got, ok := p.choose(snaps, Features{})
		want, wantOK := naiveLeast(snaps, func(s Snapshot) float64 { return float64(s.Inflight) })
		if ok != wantOK || got != want {
			t.Fatalf("choose = %d,%v want %d,%v snaps=%+v", got, ok, want, wantOK, snaps)
		}
		if ok && !snaps[got].Eligible {
			t.Fatalf("chose ineligible %d", got)
		}
	}
}

func TestLeastLoadMatchesNaiveScan(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	weights := defaultLoadWeights()
	p := leastLoadPolicy{weights: weights}
	for range 200 {
		snaps := randomSnaps(rng, 6)
		got, ok := p.choose(snaps, Features{})
		want, wantOK := naiveLeast(snaps, func(s Snapshot) float64 { return loadScore(s, weights) })
		if ok != wantOK || got != want {
			t.Fatalf("choose = %d,%v want %d,%v snaps=%+v", got, ok, want, wantOK, snaps)
		}
	}
}

func TestPoliciesSkipIneligibleWorkers(t *testing.T) {
	snaps := []Snapshot{
		{ID: "a", Eligible: false, Inflight: 0, Queue: 0, StatsOK: true},
		{ID: "b", Eligible: true, Inflight: 4, Queue: 4, StatsOK: true},
		{ID: "c", Eligible: false, Inflight: 0, Queue: 0, StatsOK: true},
	}
	policies := []policy{
		&roundRobinPolicy{rr: newRoundRobin(3)},
		leastInflightPolicy{},
		leastLoadPolicy{weights: defaultLoadWeights()},
		&p2cPolicy{weights: defaultLoadWeights(), rng: rand.New(rand.NewPCG(5, 6))},
		consistentHashPolicy{weights: defaultLoadWeights()},
		prefixAwarePolicy{weights: defaultLoadWeights(), minMatch: 1, slack: 0},
	}
	for _, p := range policies {
		for range 20 {
			i, ok := p.choose(snaps, Features{})
			if !ok || i != 1 {
				t.Fatalf("%s chose %d,%v", p.reason(), i, ok)
			}
		}
	}
}

func TestP2CPicksTheQuieterOfTwo(t *testing.T) {
	snaps := []Snapshot{
		{ID: "busy", Eligible: true, Queue: 9, StatsOK: true, BlockPressure: 0.9},
		{ID: "idle", Eligible: true, Queue: 0, StatsOK: true, BlockPressure: 0},
	}
	p := &p2cPolicy{weights: defaultLoadWeights(), rng: rand.New(rand.NewPCG(7, 8))}
	i, ok := p.choose(snaps, Features{})
	if !ok || snaps[i].ID != "idle" {
		t.Fatalf("p2c chose %d,%v", i, ok)
	}
}

func TestRoundRobinSpendsTurnsOnIneligible(t *testing.T) {
	p := &roundRobinPolicy{rr: newRoundRobin(2)}
	snaps := []Snapshot{
		{ID: "a", Eligible: false},
		{ID: "b", Eligible: true},
	}
	i, ok := p.choose(snaps, Features{})
	if !ok || i != 1 {
		t.Fatalf("first choose = %d,%v", i, ok)
	}
	i, ok = p.choose(snaps, Features{})
	if !ok || i != 1 {
		t.Fatalf("second choose = %d,%v", i, ok)
	}
}

func randomSnaps(rng *rand.Rand, n int) []Snapshot {
	out := make([]Snapshot, n)
	for i := range out {
		out[i] = Snapshot{
			ID:             string(rune('a' + i)),
			Eligible:       rng.IntN(4) != 0,
			Inflight:       rng.IntN(8),
			Queue:          rng.IntN(12),
			PendingPrefill: rng.IntN(100),
			BlockPressure:  rng.Float64(),
			StatsOK:        rng.IntN(5) != 0,
		}
	}
	return out
}
