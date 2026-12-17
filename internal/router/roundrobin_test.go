package router

import (
	"sync"
	"testing"
)

func TestRoundRobinRepeatsInOrder(t *testing.T) {
	rr := newRoundRobin(2)
	var got []int
	for range 4 {
		got = append(got, rr.pick())
	}
	want := []int{0, 1, 0, 1}
	if len(got) != len(want) {
		t.Fatalf("picks = %v", got)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("picks = %v, want %v", got, want)
		}
	}
}

func TestRoundRobinOneWorkerStaysThere(t *testing.T) {
	rr := newRoundRobin(1)
	for range 3 {
		if got := rr.pick(); got != 0 {
			t.Fatalf("pick = %d", got)
		}
	}
}

func TestRoundRobinConcurrentPicksStayInRange(t *testing.T) {
	const workers = 2
	const n = 100
	rr := newRoundRobin(workers)
	var wg sync.WaitGroup
	got := make([]int, n)
	for i := range n {
		wg.Add(1)
		go func() {
			defer wg.Done()
			got[i] = rr.pick()
		}()
	}
	wg.Wait()
	var counts [workers]int
	for _, idx := range got {
		if idx < 0 || idx >= workers {
			t.Fatalf("pick %d out of range", idx)
		}
		counts[idx]++
	}
	if counts[0] != n/2 || counts[1] != n/2 {
		t.Fatalf("counts = %v", counts)
	}
}
