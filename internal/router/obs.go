package router

import (
	"encoding/json"
	"io"
	"net/http"
	"strconv"
	"sync"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/promhttp"

	"github.com/sanchezner/inference-router/internal/clock"
)

// holds Prometheus metrics and per-request JSON log
type obs struct {
	clk clock.Clock
	log io.Writer

	reg     *prometheus.Registry
	handler http.Handler

	requests    *prometheus.CounterVec
	reasons     *prometheus.CounterVec
	ttft        prometheus.Histogram
	itl         prometheus.Histogram
	inflight    *prometheus.GaugeVec
	ejections   prometheus.Counter
	retries     prometheus.Counter
	upstream    prometheus.Counter
	shed        *prometheus.CounterVec
	prefixNodes prometheus.GaugeFunc
	predictions *prometheus.GaugeVec

	logMu sync.Mutex
}

type scoreLine struct {
	ID           string  `json:"id"`
	Eligible     bool    `json:"eligible"`
	Score        float64 `json:"score"`
	PrefixChunks int     `json:"prefix_chunks,omitempty"`
	WaitMs       int64   `json:"wait_ms,omitempty"`
}

type routeLine struct {
	At      string      `json:"at"`
	Worker  string      `json:"worker"`
	Reason  string      `json:"reason"`
	Attempt int         `json:"attempt"`
	Scores  []scoreLine `json:"scores"`
}

type requestLog struct {
	RequestID string      `json:"request_id"`
	Received  string      `json:"received"`
	Routes    []routeLine `json:"routes"`
	FirstByte string      `json:"first_byte,omitempty"`
	Finished  string      `json:"finished"`
	Status    int         `json:"status"`
	Outcome   string      `json:"outcome"`
}

type reqTrace struct {
	obs       *obs
	id        string
	received  time.Time
	routes    []routeLine
	firstByte time.Time
	lastWrite time.Time
	status    int
	outcome   string
	worker    string
	reason    string
	once      sync.Once
}

type observeWriter struct {
	http.ResponseWriter
	tr *reqTrace
}

func newObs(clk clock.Clock, log io.Writer, workers []Worker, nodes func() float64, counts func() (tp, fp, fn float64)) *obs {
	if clk == nil {
		clk = clock.System{}
	}
	if log == nil {
		log = io.Discard
	}
	reg := prometheus.NewRegistry()
	o := &obs{
		clk: clk,
		log: log,
		reg: reg,
		requests: prometheus.NewCounterVec(prometheus.CounterOpts{
			Name: "router_requests_total",
			Help: "Completions finished by the router, labelled by client status and chosen worker.",
		}, []string{"status", "worker"}),
		reasons: prometheus.NewCounterVec(prometheus.CounterOpts{
			Name: "router_routing_reason_total",
			Help: "Routing decisions by policy name.",
		}, []string{"reason"}),
		ttft: prometheus.NewHistogram(prometheus.HistogramOpts{
			Name:    "router_ttft_seconds",
			Help:    "Router-side time from receiving a completion to writing the first response byte.",
			Buckets: prometheus.DefBuckets,
		}),
		itl: prometheus.NewHistogram(prometheus.HistogramOpts{
			Name:    "router_itl_seconds",
			Help:    "Router-side gap between successive response writes.",
			Buckets: prometheus.DefBuckets,
		}),
		inflight: prometheus.NewGaugeVec(prometheus.GaugeOpts{
			Name: "router_inflight",
			Help: "Requests the router has sent to a worker and not yet finished.",
		}, []string{"worker"}),
		ejections: prometheus.NewCounter(prometheus.CounterOpts{
			Name: "router_ejections_total",
			Help: "Workers moved to ejected.",
		}),
		retries: prometheus.NewCounter(prometheus.CounterOpts{
			Name: "router_retries_total",
			Help: "Completion attempts after the first.",
		}),
		upstream: prometheus.NewCounter(prometheus.CounterOpts{
			Name: "router_upstream_errors_total",
			Help: "Connect failures, timeouts, retryable upstream statuses, and mid-stream copy errors.",
		}),
		shed: prometheus.NewCounterVec(prometheus.CounterOpts{
			Name: "router_shed_total",
			Help: "Completions refused by admission control before reaching a worker.",
		}, []string{"reason"}),
		prefixNodes: prometheus.NewGaugeFunc(prometheus.GaugeOpts{
			Name: "router_prefix_index_nodes",
			Help: "Nodes currently stored in the prefix index.",
		}, nodes),
		predictions: prometheus.NewGaugeVec(prometheus.GaugeOpts{
			Name: "router_prefix_predictions",
			Help: "Prefix predictions compared with worker-reported cached_tokens.",
		}, []string{"result"}),
	}
	reg.MustRegister(
		o.requests, o.reasons, o.ttft, o.itl, o.inflight,
		o.ejections, o.retries, o.upstream, o.shed, o.prefixNodes, o.predictions,
	)
	for _, w := range workers {
		o.inflight.WithLabelValues(w.ID).Set(0)
	}
	o.handler = promhttp.HandlerFor(reg, promhttp.HandlerOpts{})
	o.refreshPredictions(counts)
	return o
}

func (o *obs) refreshPredictions(counts func() (tp, fp, fn float64)) {
	if counts == nil {
		o.predictions.WithLabelValues("tp").Set(0)
		o.predictions.WithLabelValues("fp").Set(0)
		o.predictions.WithLabelValues("fn").Set(0)
		return
	}
	tp, fp, fn := counts()
	o.predictions.WithLabelValues("tp").Set(tp)
	o.predictions.WithLabelValues("fp").Set(fp)
	o.predictions.WithLabelValues("fn").Set(fn)
}

func (o *obs) start(id string) *reqTrace {
	return &reqTrace{
		obs:      o,
		id:       id,
		received: o.clk.Now(),
		outcome:  "failed",
		worker:   "none",
	}
}

func (o *obs) serveMetrics(w http.ResponseWriter, r *http.Request, inflight func(id string) int, workers []Worker, counts func() (tp, fp, fn float64)) {
	for _, worker := range workers {
		n := 0
		if inflight != nil {
			n = inflight(worker.ID)
		}
		o.inflight.WithLabelValues(worker.ID).Set(float64(n))
	}
	o.refreshPredictions(counts)
	o.handler.ServeHTTP(w, r)
}

func (t *reqTrace) noteRoute(worker, reason string, attempt int, scores []scoreLine) {
	if t == nil {
		return
	}
	t.worker = worker
	t.reason = reason
	t.routes = append(t.routes, routeLine{
		At:      t.obs.clk.Now().UTC().Format(time.RFC3339Nano),
		Worker:  worker,
		Reason:  reason,
		Attempt: attempt,
		Scores:  scores,
	})
	t.obs.reasons.WithLabelValues(reason).Inc()
	if attempt > 1 {
		t.obs.retries.Inc()
	}
}

func (t *reqTrace) noteWrite(now time.Time) {
	if t == nil {
		return
	}
	if t.firstByte.IsZero() {
		t.firstByte = now
		t.obs.ttft.Observe(now.Sub(t.received).Seconds())
	} else if !t.lastWrite.IsZero() {
		gap := now.Sub(t.lastWrite).Seconds()
		if gap < 0 {
			gap = 0
		}
		t.obs.itl.Observe(gap)
	}
	t.lastWrite = now
}

func (t *reqTrace) noteStatus(code int) {
	if t == nil || code == 0 {
		return
	}
	t.status = code
}

func (t *reqTrace) noteUpstreamError() {
	if t == nil {
		return
	}
	t.obs.upstream.Inc()
}

func (t *reqTrace) finish(outcome string) {
	if t == nil {
		return
	}
	t.once.Do(func() {
		if outcome != "" {
			t.outcome = outcome
		}
		status := t.status
		if status == 0 {
			status = http.StatusOK
			if t.outcome != "finished" {
				status = http.StatusServiceUnavailable
			}
		}
		t.status = status
		t.obs.requests.WithLabelValues(strconv.Itoa(status), t.worker).Inc()
		line := requestLog{
			RequestID: t.id,
			Received:  t.received.UTC().Format(time.RFC3339Nano),
			Routes:    t.routes,
			Finished:  t.obs.clk.Now().UTC().Format(time.RFC3339Nano),
			Status:    status,
			Outcome:   t.outcome,
		}
		if line.Routes == nil {
			line.Routes = []routeLine{}
		}
		if !t.firstByte.IsZero() {
			line.FirstByte = t.firstByte.UTC().Format(time.RFC3339Nano)
		}
		raw, err := json.Marshal(line)
		if err != nil {
			return
		}
		t.obs.logMu.Lock()
		_, _ = t.obs.log.Write(append(raw, '\n'))
		t.obs.logMu.Unlock()
	})
}

func (w *observeWriter) WriteHeader(code int) {
	w.tr.noteStatus(code)
	w.ResponseWriter.WriteHeader(code)
}

func (w *observeWriter) Write(p []byte) (int, error) {
	n, err := w.ResponseWriter.Write(p)
	if n > 0 {
		w.tr.noteWrite(w.tr.obs.clk.Now())
		if w.tr.status == 0 {
			w.tr.noteStatus(http.StatusOK)
		}
	}
	return n, err
}

func (w *observeWriter) Unwrap() http.ResponseWriter {
	return w.ResponseWriter
}

func candidateScores(snaps []Snapshot, weights LoadWeights) []scoreLine {
	out := make([]scoreLine, len(snaps))
	for i, s := range snaps {
		out[i] = scoreLine{
			ID:           s.ID,
			Eligible:     s.Eligible,
			Score:        loadScore(s, weights),
			PrefixChunks: s.PrefixChunks,
			WaitMs:       s.Wait.Milliseconds(),
		}
	}
	return out
}
