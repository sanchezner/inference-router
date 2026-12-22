package router

import (
	"encoding/binary"
	"hash/fnv"
)

type consistentHashPolicy struct {
	weights LoadWeights
}

func (p consistentHashPolicy) reason() string { return PolicyConsistentHash }

func (p consistentHashPolicy) choose(snaps []Snapshot, feat Features) (int, bool) {
	if !feat.HasText {
		return pickBest(snaps, func(s Snapshot) float64 { return loadScore(s, p.weights) })
	}
	best := -1
	var bestScore uint64
	for i, s := range snaps {
		if !s.Eligible {
			continue
		}
		score := rendezvous(feat.HashKey, s.ID)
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

func rendezvous(key uint64, id string) uint64 {
	h := fnv.New64a()
	var buf [8]byte
	binary.LittleEndian.PutUint64(buf[:], key)
	_, _ = h.Write(buf[:])
	_, _ = h.Write([]byte(id))
	return h.Sum64()
}

// prefers a worker that already saw this prompt... unlessss
type prefixAwarePolicy struct {
	weights  LoadWeights
	minMatch int
	slack    float64
}

func (p prefixAwarePolicy) reason() string { return PolicyPrefixAware }

func (p prefixAwarePolicy) choose(snaps []Snapshot, _ Features) (int, bool) {
	bestLoad, ok := quietest(snaps, p.weights)
	if !ok {
		return 0, false
	}
	best := -1
	bestChunks := 0
	var bestScore float64
	for i, s := range snaps {
		if !s.Eligible || s.PrefixChunks < p.minMatch {
			continue
		}
		score := loadScore(s, p.weights)
		if score > bestLoad+p.slack {
			continue
		}
		if best < 0 || s.PrefixChunks > bestChunks || (s.PrefixChunks == bestChunks && score < bestScore) {
			best = i
			bestChunks = s.PrefixChunks
			bestScore = score
		}
	}
	if best < 0 {
		return pickBest(snaps, func(s Snapshot) float64 { return loadScore(s, p.weights) })
	}
	return best, true
}

func quietest(snaps []Snapshot, w LoadWeights) (float64, bool) {
	best := 0.0
	ok := false
	for _, s := range snaps {
		if !s.Eligible {
			continue
		}
		score := loadScore(s, w)
		if !ok || score < best {
			best = score
			ok = true
		}
	}
	return best, ok
}
