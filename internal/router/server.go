package router

import (
	"encoding/json"
	"net/http"

	"github.com/sanchezner/inference-router/internal/clock"
)

type Server struct {
	cfg    Config
	client *http.Client
	policy policy
	clk    clock.Clock
	health *pool
	stats  *statsBoard
}

func New(cfg Config) (*Server, error) {
	return newWithClock(cfg, clock.System{})
}

// New with a caller-supplied clock so tests can fire timeouts w/o sleeping
func NewWithClock(cfg Config, clk clock.Clock) (*Server, error) {
	return newWithClock(cfg, clk)
}

func newWithClock(cfg Config, clk clock.Clock) (*Server, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	if clk == nil {
		clk = clock.System{}
	}
	workers := make([]Worker, len(cfg.Workers))
	copy(workers, cfg.Workers)
	cfg.Workers = workers
	client := newUpstream(clk, cfg.Timeouts)
	pol, err := newPolicy(cfg.Policy, len(cfg.Workers), cfg.Load, 1)
	if err != nil {
		return nil, err
	}
	return &Server{
		cfg:    cfg,
		client: client,
		policy: pol,
		clk:    clk,
		health: newPool(cfg, clk, client),
		stats:  newStatsBoard(cfg, clk, client),
	}, nil
}

func (s *Server) Start() {
	s.health.Start()
	s.stats.Start()
}

func (s *Server) Close() {
	s.health.Close()
	s.stats.Close()
}

func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /health", handleHealth)           // proc is up
	mux.HandleFunc("GET /admin/workers", s.handleWorkers) // id, URL, and state in file order
	mux.HandleFunc("POST /admin/workers/{id}/drain", s.handleDrain)
	mux.HandleFunc("POST /v1/completions", s.handleCompletions)
	return mux
}

type healthBody struct {
	Status string `json:"status"`
}

func handleHealth(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, healthBody{Status: "ok"})
}

type listedWorker struct {
	ID    string `json:"id"`
	URL   string `json:"url"`
	State string `json:"state"`
}

type workerList struct {
	Workers []listedWorker `json:"workers"`
}

func (s *Server) handleWorkers(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, workerList{Workers: s.health.snapshot()})
}

type drainBody struct {
	ID    string `json:"id"`
	State string `json:"state"`
}

func (s *Server) handleDrain(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	if !s.health.drain(id) {
		writeJSON(w, http.StatusNotFound, drainBody{ID: id, State: ""})
		return
	}
	writeJSON(w, http.StatusOK, drainBody{ID: id, State: StateDraining})
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	body, err := json.Marshal(v)
	if err != nil {
		panic(err)
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_, _ = w.Write(body)
}
