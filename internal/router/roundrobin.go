package router

import "sync/atomic"

type roundRobin struct {
	n    uint64
	next atomic.Uint64
}

func newRoundRobin(n int) *roundRobin {
	if n < 1 {
		panic("round-robin needs a worker")
	}
	return &roundRobin{n: uint64(n)}
}

func (r *roundRobin) pick() int {
	ticket := r.next.Add(1) - 1
	return int(ticket % r.n)
}
