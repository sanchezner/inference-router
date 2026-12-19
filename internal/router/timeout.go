package router

import (
	"context"
	"io"
	"sync"
	"time"

	"github.com/sanchezner/inference-router/internal/clock"
)

// cancels context when clock passes duration
func withClockTimeout(parent context.Context, clk clock.Clock, d time.Duration) (context.Context, func()) {
	ctx, cancel := context.WithCancel(parent)
	timer := clk.NewTimer(d)
	done := make(chan struct{})
	go func() {
		select {
		case <-timer.C():
			cancel()
		case <-done:
		case <-parent.Done():
			cancel()
		}
	}()
	var once sync.Once
	stop := func() {
		once.Do(func() {
			timer.Stop()
			close(done)
		})
	}
	return ctx, stop
}

func closerFunc(r io.Reader) func() {
	c, ok := r.(io.Closer)
	if !ok {
		return func() {}
	}
	var once sync.Once
	return func() {
		once.Do(func() { _ = c.Close() })
	}
}

func watchCtx[T any](ctx context.Context, closeSrc func(), fn func() (T, error)) (T, error) {
	var zero T
	if err := ctx.Err(); err != nil {
		return zero, err
	}
	done := make(chan struct{})
	defer close(done)
	go func() {
		select {
		case <-ctx.Done():
			closeSrc()
		case <-done:
		}
	}()
	return fn()
}

func watchIdle[T any](ctx context.Context, clk clock.Clock, idle time.Duration, closeSrc func(), fn func() (T, error)) (T, error) {
	var zero T
	if err := ctx.Err(); err != nil {
		return zero, err
	}
	timer := clk.NewTimer(idle)
	done := make(chan struct{})
	defer func() {
		timer.Stop()
		close(done)
	}()
	go func() {
		select {
		case <-timer.C():
			closeSrc()
		case <-ctx.Done():
			closeSrc()
		case <-done:
		}
	}()
	return fn()
}
