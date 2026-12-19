package clock

import (
	"context"
	"sync"
	"time"
)

// single deadline
type Timer interface {
	C() <-chan time.Time
	Stop() bool
}

type Clock interface {
	Now() time.Time
	After(d time.Duration) <-chan time.Time
	NewTimer(d time.Duration) Timer
}

type System struct{}

func (System) Now() time.Time { return time.Now() }

func (System) After(d time.Duration) <-chan time.Time { return time.After(d) }

type systemTimer struct{ t *time.Timer }

func (System) NewTimer(d time.Duration) Timer {
	if d < 0 {
		d = 0
	}
	return systemTimer{time.NewTimer(d)}
}

func (t systemTimer) C() <-chan time.Time { return t.t.C }

func (t systemTimer) Stop() bool { return t.t.Stop() }

type Fake struct {
	mu      sync.Mutex
	now     time.Time
	waiters []waiter
	// closed and replaced whenever a waiter is added
	changed chan struct{}
}

type waiter struct {
	at    time.Time
	ch    chan time.Time
	timer *fakeTimer
}

type fakeTimer struct {
	f  *Fake
	ch chan time.Time
}

func NewFake(start time.Time) *Fake {
	return &Fake{now: start, changed: make(chan struct{})}
}

func (f *Fake) Now() time.Time {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.now
}

func (f *Fake) After(d time.Duration) <-chan time.Time {
	f.mu.Lock()
	defer f.mu.Unlock()
	ch := make(chan time.Time, 1)
	if d <= 0 {
		ch <- f.now
		return ch
	}
	f.addWaiterLocked(f.now.Add(d), ch, nil)
	return ch
}

func (f *Fake) NewTimer(d time.Duration) Timer {
	f.mu.Lock()
	defer f.mu.Unlock()
	ch := make(chan time.Time, 1)
	t := &fakeTimer{f: f, ch: ch}
	if d <= 0 {
		ch <- f.now
		return t
	}
	f.addWaiterLocked(f.now.Add(d), ch, t)
	return t
}

func (t *fakeTimer) C() <-chan time.Time { return t.ch }

func (t *fakeTimer) Stop() bool {
	t.f.mu.Lock()
	defer t.f.mu.Unlock()
	for i, w := range t.f.waiters {
		if w.timer != t {
			continue
		}
		t.f.waiters = append(t.f.waiters[:i], t.f.waiters[i+1:]...)
		return true
	}
	return false
}

func (f *Fake) addWaiterLocked(at time.Time, ch chan time.Time, timer *fakeTimer) {
	f.waiters = append(f.waiters, waiter{at: at, ch: ch, timer: timer})
	close(f.changed)
	f.changed = make(chan struct{})
}

func (f *Fake) Advance(d time.Duration) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.now = f.now.Add(d)
	f.fire()
}

func (f *Fake) Set(t time.Time) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.now = t
	f.fire()
}

func (f *Fake) BlockUntil(ctx context.Context, n int) error {
	for {
		f.mu.Lock()
		if len(f.waiters) >= n {
			f.mu.Unlock()
			return nil
		}
		changed := f.changed
		f.mu.Unlock()
		select {
		case <-changed:
		case <-ctx.Done():
			return ctx.Err()
		}
	}
}

func (f *Fake) fire() {
	kept := f.waiters[:0]
	for _, w := range f.waiters {
		if w.at.After(f.now) {
			kept = append(kept, w)
			continue
		}
		w.ch <- f.now
	}
	f.waiters = kept
}
