package router

import (
	"context"
	"io"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/sanchezner/inference-router/internal/clock"
	"github.com/sanchezner/inference-router/internal/contract"
)

const maxBackoffShift = 5

type pool struct {
	mu      sync.Mutex
	workers []seat
	cfg     Health
	urls    []string
	clk     clock.Clock
	client  *http.Client
	ttfb    time.Duration
	onEject func()

	startOnce sync.Once
	stopOnce  sync.Once
	cancel    context.CancelFunc
	done      chan struct{}
}

type seat struct {
	id        string
	state     string
	fails     int
	successes int
	backoff   time.Duration
	nextProbe time.Time
}

func newPool(cfg Config, clk clock.Clock, client *http.Client) *pool {
	now := clk.Now()
	workers := make([]seat, len(cfg.Workers))
	urls := make([]string, len(cfg.Workers))
	for i, w := range cfg.Workers {
		workers[i] = seat{
			id:        w.ID,
			state:     StateHealthy,
			backoff:   cfg.Health.Backoff,
			nextProbe: now.Add(cfg.Health.Interval),
		}
		urls[i] = w.URL
	}
	return &pool{
		workers: workers,
		cfg:     cfg.Health,
		urls:    urls,
		clk:     clk,
		client:  client,
		ttfb:    cfg.Timeouts.TimeToFirstByte,
		done:    make(chan struct{}),
	}
}

func (p *pool) Start() {
	p.startOnce.Do(func() {
		ctx, cancel := context.WithCancel(context.Background())
		p.cancel = cancel
		go p.loop(ctx)
	})
}

func (p *pool) Close() {
	p.stopOnce.Do(func() {
		if p.cancel == nil {
			close(p.done)
			return
		}
		p.cancel()
		<-p.done
	})
}

func (p *pool) loop(ctx context.Context) {
	defer close(p.done)
	for {
		wait := p.untilNext()
		timer := p.clk.NewTimer(wait)
		select {
		case <-timer.C():
			p.probeDue(ctx)
		case <-ctx.Done():
			timer.Stop()
			return
		}
	}
}

func (p *pool) untilNext() time.Duration {
	p.mu.Lock()
	defer p.mu.Unlock()
	now := p.clk.Now()
	var wait time.Duration
	for i, w := range p.workers {
		d := w.nextProbe.Sub(now)
		if d < 0 {
			d = 0
		}
		if i == 0 || d < wait {
			wait = d
		}
	}
	return wait
}

func (p *pool) probeDue(ctx context.Context) {
	p.mu.Lock()
	now := p.clk.Now()
	type job struct {
		i   int
		url string
	}
	var jobs []job
	for i, w := range p.workers {
		if w.nextProbe.After(now) {
			continue
		}
		jobs = append(jobs, job{i: i, url: p.urls[i]})
		p.workers[i].nextProbe = now.Add(p.waitAfterLocked(i))
	}
	p.mu.Unlock()

	for _, j := range jobs {
		if ctx.Err() != nil {
			return
		}
		p.observeProbe(j.i, p.probe(ctx, j.url))
	}
}

func (p *pool) waitAfterLocked(i int) time.Duration {
	if p.workers[i].state == StateEjected {
		return p.workers[i].backoff
	}
	return p.cfg.Interval
}

func (p *pool) probe(ctx context.Context, origin string) bool {
	ctx, stop := withClockTimeout(ctx, p.clk, p.ttfb)
	defer stop()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, strings.TrimRight(origin, "/")+"/health", nil)
	if err != nil {
		return false
	}
	resp, err := p.client.Do(req)
	if err != nil {
		return false
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		return false
	}
	h, err := contract.ParseHealth(body)
	return err == nil && resp.StatusCode == http.StatusOK && h.Status == contract.HealthOK
}

func (p *pool) eligible(i int) bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	state := p.workers[i].state
	return state == StateHealthy || state == StateSuspect
}

func (p *pool) snapshot() []listedWorker {
	p.mu.Lock()
	defer p.mu.Unlock()
	out := make([]listedWorker, len(p.workers))
	for i, w := range p.workers {
		out[i] = listedWorker{ID: w.id, URL: p.urls[i], State: w.state}
	}
	return out
}

func (p *pool) drain(id string) bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	for i := range p.workers {
		if p.workers[i].id != id {
			continue
		}
		p.workers[i].state = StateDraining
		p.workers[i].fails = 0
		p.workers[i].successes = 0
		return true
	}
	return false
}

func (p *pool) fail(id string) {
	p.mu.Lock()
	defer p.mu.Unlock()
	i := p.indexLocked(id)
	if i < 0 {
		return
	}
	p.failLocked(i)
}

func (p *pool) succeed(id string) {
	p.mu.Lock()
	defer p.mu.Unlock()
	i := p.indexLocked(id)
	if i < 0 {
		return
	}
	p.succeedLocked(i)
}

func (p *pool) observeProbe(i int, ok bool) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if ok {
		p.succeedLocked(i)
		return
	}
	p.failLocked(i)
}

func (p *pool) failLocked(i int) {
	w := &p.workers[i]
	if w.state == StateDraining {
		return
	}
	now := p.clk.Now()
	if w.state == StateEjected {
		w.successes = 0
		w.backoff = p.growBackoff(w.backoff)
		w.nextProbe = now.Add(w.backoff)
		return
	}
	w.fails++
	w.successes = 0
	if w.fails >= p.cfg.FailuresToEject {
		w.state = StateEjected
		w.backoff = p.cfg.Backoff
		w.nextProbe = now.Add(w.backoff)
		if p.onEject != nil {
			p.onEject()
		}
		return
	}
	w.state = StateSuspect
}

func (p *pool) succeedLocked(i int) {
	w := &p.workers[i]
	if w.state == StateDraining {
		return
	}
	if w.state == StateEjected {
		w.successes++
		w.fails = 0
		if w.successes >= p.cfg.SuccessesToReinstate {
			w.state = StateHealthy
			w.successes = 0
			w.backoff = p.cfg.Backoff
			w.nextProbe = p.clk.Now().Add(p.cfg.Interval)
		}
		return
	}
	w.state = StateHealthy
	w.fails = 0
	w.successes = 0
}

func (p *pool) indexLocked(id string) int {
	for i, w := range p.workers {
		if w.id == id {
			return i
		}
	}
	return -1
}

func (p *pool) growBackoff(d time.Duration) time.Duration {
	next := d * 2
	cap := p.cfg.Backoff << maxBackoffShift
	if next < d || cap < p.cfg.Backoff {
		return d
	}
	if next > cap {
		return cap
	}
	return next
}
