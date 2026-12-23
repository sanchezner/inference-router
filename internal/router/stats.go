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

// holds the last poll of each worker + the requests the router has sent since that poll
type statsBoard struct {
	mu      sync.Mutex
	urls    []string
	clk     clock.Clock
	client  *http.Client
	timeout time.Duration
	every   time.Duration

	inflight      []int
	held          int
	sentSince     []int
	finishedSince []int
	stats         []contract.Stats
	statsAt       []time.Time
	statsOK       []bool
	instance      []string
	rate          []serviceRate
	onRestart     func(i int)

	startOnce sync.Once
	stopOnce  sync.Once
	cancel    context.CancelFunc
	done      chan struct{}
}

func newStatsBoard(cfg Config, clk clock.Clock, client *http.Client) *statsBoard {
	n := len(cfg.Workers)
	urls := make([]string, n)
	for i, w := range cfg.Workers {
		urls[i] = w.URL
	}
	every := cfg.StatsInterval
	if every <= 0 {
		every = cfg.Health.Interval
	}
	return &statsBoard{
		urls:          urls,
		clk:           clk,
		client:        client,
		timeout:       cfg.Timeouts.TimeToFirstByte,
		every:         every,
		inflight:      make([]int, n),
		sentSince:     make([]int, n),
		finishedSince: make([]int, n),
		stats:         make([]contract.Stats, n),
		statsAt:       make([]time.Time, n),
		statsOK:       make([]bool, n),
		instance:      make([]string, n),
		rate:          make([]serviceRate, n),
		done:          make(chan struct{}),
	}
}

func (b *statsBoard) Start() {
	b.startOnce.Do(func() {
		ctx, cancel := context.WithCancel(context.Background())
		b.cancel = cancel
		go b.loop(ctx)
	})
}

func (b *statsBoard) Close() {
	b.stopOnce.Do(func() {
		if b.cancel == nil {
			close(b.done)
			return
		}
		b.cancel()
		<-b.done
	})
}

func (b *statsBoard) loop(ctx context.Context) {
	defer close(b.done)
	b.pollAll(ctx)
	for {
		timer := b.clk.NewTimer(b.every)
		select {
		case <-timer.C():
			b.pollAll(ctx)
		case <-ctx.Done():
			timer.Stop()
			return
		}
	}
}

func (b *statsBoard) pollAll(ctx context.Context) {
	for i, url := range b.urls {
		if ctx.Err() != nil {
			return
		}
		st, ok := b.poll(ctx, url)
		b.mu.Lock()
		restart := false
		if ok {
			if b.instance[i] != "" && b.instance[i] != st.InstanceID {
				restart = true
				b.rate[i] = serviceRate{}
			}
			if prev := b.stats[i]; b.statsOK[i] && !restart {
				backlogged := prev.RequestsWaiting > 0 && st.RequestsWaiting > 0
				b.rate[i].observe(b.clk.Now().Sub(b.statsAt[i]), backlogged,
					st.Counters.RequestsFinished-prev.Counters.RequestsFinished)
			}
			b.instance[i] = st.InstanceID
			b.stats[i] = st
			b.statsAt[i] = b.clk.Now()
			b.statsOK[i] = true
			b.sentSince[i] = 0
			b.finishedSince[i] = 0
		} else {
			b.statsOK[i] = false
		}
		hook := b.onRestart
		b.mu.Unlock()
		if restart && hook != nil {
			hook(i)
		}
	}
}

func (b *statsBoard) poll(ctx context.Context, origin string) (contract.Stats, bool) {
	ctx, stop := withClockTimeout(ctx, b.clk, b.timeout)
	defer stop()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, strings.TrimRight(origin, "/")+"/stats", nil)
	if err != nil {
		return contract.Stats{}, false
	}
	resp, err := b.client.Do(req)
	if err != nil {
		return contract.Stats{}, false
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil || resp.StatusCode != http.StatusOK {
		return contract.Stats{}, false
	}
	st, err := contract.ParseStats(body)
	if err != nil {
		return contract.Stats{}, false
	}
	return st, true
}

func (b *statsBoard) enter(max int) bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	if max > 0 && b.held >= max {
		return false
	}
	b.held++
	return true
}

func (b *statsBoard) leave() {
	b.mu.Lock()
	if b.held > 0 {
		b.held--
	}
	b.mu.Unlock()
}

// reserves a slot on worker i; check and increment share one lock so a burst cant pass the cap
func (b *statsBoard) tryBegin(i, limit int) bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	if limit > 0 && b.inflight[i] >= limit {
		return false
	}
	b.inflight[i]++
	b.sentSince[i]++
	return true
}

func (b *statsBoard) end(i int) {
	b.mu.Lock()
	if b.inflight[i] > 0 {
		b.inflight[i]--
	}
	b.finishedSince[i]++
	b.mu.Unlock()
}

func (b *statsBoard) inflightTotal() int {
	b.mu.Lock()
	defer b.mu.Unlock()
	n := 0
	for _, v := range b.inflight {
		n += v
	}
	return n
}

func (b *statsBoard) inflightAt(i int) int {
	b.mu.Lock()
	defer b.mu.Unlock()
	if i < 0 || i >= len(b.inflight) {
		return 0
	}
	return b.inflight[i]
}

func (b *statsBoard) snapshots(ids []string, eligible []bool) []Snapshot {
	b.mu.Lock()
	defer b.mu.Unlock()
	now := b.clk.Now()
	out := make([]Snapshot, len(ids))
	for i, id := range ids {
		s := Snapshot{
			ID:       id,
			Eligible: eligible[i],
			Inflight: b.inflight[i],
			Queue:    b.inflight[i],
		}
		if b.statsOK[i] && now.Sub(b.statsAt[i]) <= 2*b.every {
			st := b.stats[i]
			queue := st.RequestsRunning + st.RequestsWaiting + b.sentSince[i] - b.finishedSince[i]
			if queue < 0 {
				queue = 0
			}
			s.Queue = queue
			s.PendingPrefill = st.PendingPrefillTokens
			if st.BlocksTotal > 0 {
				s.BlockPressure = 1 - float64(st.BlocksFree)/float64(st.BlocksTotal)
			}
			s.StatsOK = true
			// empty queue = no wait, whatever the router sent since the poll
			if perSec, ok := b.rate[i].perSecond(); ok && st.RequestsWaiting > 0 {
				ahead := max(0, st.RequestsWaiting+b.sentSince[i]-b.finishedSince[i])
				s.Wait = time.Duration(float64(ahead) / perSec * float64(time.Second))
			}
		}
		out[i] = s
	}
	return out
}
