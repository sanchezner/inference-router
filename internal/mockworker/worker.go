package mockworker

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"sync"

	"github.com/sanchezner/inference-router/internal/clock"
	"github.com/sanchezner/inference-router/internal/contract"
)

var errStopped = errors.New("mockworker: loop stopped")

// simulated worker
type Worker struct {
	cfg  Config
	clk  clock.Clock
	sim  *sim
	cmds chan func(*sim)

	stopped   chan struct{}
	dead      chan struct{}
	drained   chan struct{}
	drainOnce sync.Once
}

func New(cfg Config, clk clock.Clock) (*Worker, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	id := make([]byte, 8)
	if _, err := rand.Read(id); err != nil {
		return nil, err
	}
	return &Worker{
		cfg:     cfg,
		clk:     clk,
		sim:     newSim(cfg, hex.EncodeToString(id), clk.Now().Add(cfg.StartupDelay)),
		cmds:    make(chan func(*sim)),
		stopped: make(chan struct{}),
		dead:    make(chan struct{}),
		drained: make(chan struct{}),
	}, nil
}

func (w *Worker) Dead() <-chan struct{} { return w.dead }

func (w *Worker) Drained() <-chan struct{} { return w.drained }

func (w *Worker) Drain(ctx context.Context) error {
	return w.do(ctx, func(s *sim) { s.draining = true })
}

// loop until ctx ends/the worker dies (called once)
func (w *Worker) Run(ctx context.Context) error {
	defer close(w.stopped)
	s := w.sim
	for {
		st, ok := s.plan()
		if !ok {
			if s.draining && s.idle() {
				w.drainOnce.Do(func() { close(w.drained) })
			}
			select {
			case f := <-w.cmds:
				f(s)
			case <-ctx.Done():
				return ctx.Err()
			}
			continue
		}
		timer := w.clk.After(w.cfg.scale(st.dur))
	wait:
		for {
			select {
			case f := <-w.cmds:
				f(s)
			case <-timer:
				break wait
			case <-ctx.Done():
				return ctx.Err()
			}
		}
		for _, e := range s.finish(st) {
			e.req.out.push(e.ev)
		}
		if w.cfg.DieAfter > 0 && s.counters.TokensGenerated >= w.cfg.DieAfter {
			close(w.dead)
			return nil
		}
	}
}

func (w *Worker) do(ctx context.Context, f func(*sim)) error {
	done := make(chan struct{})
	select {
	case w.cmds <- func(s *sim) { f(s); close(done) }:
	case <-ctx.Done():
		return ctx.Err()
	case <-w.stopped:
		return errStopped
	}
	<-done
	return nil
}

func (w *Worker) Stats(ctx context.Context) (contract.Stats, error) {
	var st contract.Stats
	err := w.do(ctx, func(s *sim) { st = s.stats() })
	return st, err
}

type stream struct {
	mu     sync.Mutex
	buf    []event
	notify chan struct{}
}

func newStream() *stream { return &stream{notify: make(chan struct{}, 1)} }

func (s *stream) push(e event) {
	s.mu.Lock()
	s.buf = append(s.buf, e)
	s.mu.Unlock()
	select {
	case s.notify <- struct{}{}:
	default:
	}
}

func (s *stream) take() []event {
	s.mu.Lock()
	defer s.mu.Unlock()
	b := s.buf
	s.buf = nil
	return b
}
