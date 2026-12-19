package clock

import (
	"context"
	"sync"
	"testing"
	"time"
)

// compiler proof that confirms System and *Fake have Now() time.Time
var (
	_ Clock = System{}
	_ Clock = (*Fake)(nil)
)

func TestFakeSetAndAdvance(t *testing.T) {
	start := time.Date(2026, 11, 2, 15, 0, 0, 0, time.UTC)
	f := NewFake(start)
	if got := f.Now(); !got.Equal(start) {
		t.Fatalf("Now() = %s, want %s", got, start)
	}

	f.Advance(30 * time.Second)
	if got, want := f.Now(), start.Add(30*time.Second); !got.Equal(want) {
		t.Fatalf("after Advance, Now() = %s, want %s", got, want)
	}

	f.Advance(-10 * time.Second)
	if got, want := f.Now(), start.Add(20*time.Second); !got.Equal(want) {
		t.Fatalf("after negative Advance, Now() = %s, want %s", got, want)
	}

	next := start.Add(time.Hour)
	f.Set(next)
	if got := f.Now(); !got.Equal(next) {
		t.Fatalf("after Set, Now() = %s, want %s", got, next)
	}
}

func TestFakeNowRacesWithAdvance(t *testing.T) {
	start := time.Unix(1_700_000_000, 0).UTC()
	f := NewFake(start)

	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		for i := 0; i < 1000; i++ {
			f.Advance(time.Millisecond)
		}
	}()
	go func() {
		defer wg.Done()
		for i := 0; i < 1000; i++ {
			_ = f.Now()
		}
	}()
	wg.Wait()

	want := start.Add(1000 * time.Millisecond)
	if got := f.Now(); !got.Equal(want) {
		t.Fatalf("Now() = %s, want %s", got, want)
	}
}

func TestFakeAfterFiresOnlyWhenDue(t *testing.T) {
	start := time.Unix(1_700_000_000, 0).UTC()
	f := NewFake(start)
	ch := f.After(10 * time.Second)

	f.Advance(9 * time.Second)
	select {
	case <-ch:
		t.Fatal("After fired before its deadline")
	default:
	}

	f.Advance(time.Second)
	select {
	case got := <-ch:
		if want := start.Add(10 * time.Second); !got.Equal(want) {
			t.Fatalf("fired with %s, want %s", got, want)
		}
	default:
		t.Fatal("After did not fire at its deadline")
	}
}

func TestFakeAfterNonPositiveFiresAtOnce(t *testing.T) {
	f := NewFake(time.Unix(0, 0))
	select {
	case <-f.After(0):
	default:
		t.Fatal("After(0) did not fire at once")
	}
	if err := f.BlockUntil(canceled(), 1); err == nil {
		t.Fatal("After(0) was counted as a waiter")
	}
}

func TestFakeSetFiresPastWaiters(t *testing.T) {
	start := time.Unix(0, 0)
	f := NewFake(start)
	a := f.After(time.Second)
	b := f.After(time.Hour)
	f.Set(start.Add(time.Minute))
	select {
	case <-a:
	default:
		t.Fatal("waiter due before the new time did not fire")
	}
	select {
	case <-b:
		t.Fatal("waiter due after the new time fired")
	default:
	}
}

func TestFakeBlockUntilWaitsForAfter(t *testing.T) {
	f := NewFake(time.Unix(0, 0))
	done := make(chan error, 1)
	go func() { done <- f.BlockUntil(context.Background(), 2) }()

	f.After(time.Second)
	f.After(time.Second)
	if err := <-done; err != nil {
		t.Fatalf("BlockUntil: %v", err)
	}
}

func TestFakeBlockUntilHonorsContext(t *testing.T) {
	f := NewFake(time.Unix(0, 0))
	if err := f.BlockUntil(canceled(), 1); err != context.Canceled {
		t.Fatalf("BlockUntil = %v, want context.Canceled", err)
	}
}

func canceled() context.Context {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	return ctx
}

func TestFakeTimerStopDropsTheWaiter(t *testing.T) {
	f := NewFake(time.Unix(0, 0))
	timer := f.NewTimer(time.Second)
	if !timer.Stop() {
		t.Fatal("Stop returned false before the deadline")
	}
	if err := f.BlockUntil(canceled(), 1); err == nil {
		t.Fatal("stopped timer was still waiting")
	}
	f.Advance(time.Hour)
	select {
	case <-timer.C():
		t.Fatal("stopped timer fired")
	default:
	}
}

func TestFakeTimerFiresWhenDue(t *testing.T) {
	start := time.Unix(1_700_000_000, 0).UTC()
	f := NewFake(start)
	timer := f.NewTimer(10 * time.Second)
	f.Advance(9 * time.Second)
	select {
	case <-timer.C():
		t.Fatal("timer fired early")
	default:
	}
	f.Advance(time.Second)
	select {
	case got := <-timer.C():
		if want := start.Add(10 * time.Second); !got.Equal(want) {
			t.Fatalf("fired at %s, want %s", got, want)
		}
	default:
		t.Fatal("timer did not fire")
	}
	if timer.Stop() {
		t.Fatal("Stop returned true after the timer fired")
	}
}

func TestSystemTimerStops(t *testing.T) {
	timer := (System{}).NewTimer(time.Hour)
	if !timer.Stop() {
		t.Fatal("Stop returned false")
	}
}

func TestSystemTracksWallClock(t *testing.T) {
	before := time.Now()
	got := (System{}).Now()
	after := time.Now()
	if got.Before(before) || got.After(after) {
		t.Fatalf("System.Now() = %s, want a time from %s to %s", got, before, after)
	}
}
