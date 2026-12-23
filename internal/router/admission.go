package router

import (
	"math"
	"net/http"
	"strconv"
	"time"

	"github.com/sanchezner/inference-router/internal/contract"
)

// why a request was refused; also the label on router_shed_total
const (
	shedGlobalCap   = "global_cap"
	shedWorkerCap   = "worker_cap"
	shedQueueBudget = "queue_budget"
)

const (
	rateMemory   = 2 * time.Second
	rateEvidence = 500 * time.Millisecond // backlogged time needed inside memory before rate is beleived
)

// completions per second a worker manages while it has a backlog
type serviceRate struct {
	finished float64
	busy     float64 // in seconds
}

func (r *serviceRate) observe(dt time.Duration, backlogged bool, finished int) {
	if dt <= 0 || finished < 0 {
		return
	}
	keep := math.Exp(-dt.Seconds() / rateMemory.Seconds())
	r.finished *= keep
	r.busy *= keep
	if backlogged {
		r.finished += float64(finished)
		r.busy += dt.Seconds()
	}
}

func (r serviceRate) perSecond() (float64, bool) {
	if r.busy < rateEvidence.Seconds() || r.finished < 1 {
		return 0, false
	}
	return r.finished / r.busy, true
}

// what stopped admission from using a worker
type refusal struct {
	reason string
	wait   time.Duration // shortest estimate among workers over budget
}

// removes workers that are full from the policy's choices
func (s *Server) admit(snaps []Snapshot) refusal {
	var out refusal
	for i := range snaps {
		if !snaps[i].Eligible {
			continue
		}
		if limit := s.cfg.MaxInflightPerWorker; limit > 0 && snaps[i].Inflight >= limit {
			snaps[i].Eligible = false
			if out.reason == "" {
				out.reason = shedWorkerCap
			}
			continue
		}
		if budget := s.cfg.QueueBudget; budget > 0 && snaps[i].Wait > budget {
			snaps[i].Eligible = false
			out.reason = shedQueueBudget
			if out.wait == 0 || snaps[i].Wait < out.wait {
				out.wait = snaps[i].Wait
			}
		}
	}
	return out
}

// 429: the workers are alive, but no room
func writeShed(w http.ResponseWriter, wait time.Duration) {
	body, err := (contract.ErrorInfo{
		Type:    contract.TypeQueueFull,
		Message: "router is shedding load",
	}).MarshalBody()
	if err != nil {
		panic(err)
	}
	seconds := max(1, int(math.Ceil(wait.Seconds())))
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Retry-After", strconv.Itoa(seconds))
	w.WriteHeader(http.StatusTooManyRequests)
	_, _ = w.Write(body)
}
