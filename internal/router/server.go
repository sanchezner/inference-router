package router

import (
	"encoding/json"
	"net/http"
)

type Server struct {
	cfg    Config
	client *http.Client
	rr     *roundRobin
}

func New(cfg Config) (*Server, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	workers := make([]Worker, len(cfg.Workers))
	copy(workers, cfg.Workers)
	cfg.Workers = workers
	return &Server{
		cfg:    cfg,
		client: newUpstream(),
		rr:     newRoundRobin(len(cfg.Workers)),
	}, nil
}

func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /health", handleHealth)           // proc is up
	mux.HandleFunc("GET /admin/workers", s.handleWorkers) // config id and URL in file order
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
	ID  string `json:"id"`
	URL string `json:"url"`
}

type workerList struct {
	Workers []listedWorker `json:"workers"`
}

func (s *Server) handleWorkers(w http.ResponseWriter, r *http.Request) {
	listed := make([]listedWorker, len(s.cfg.Workers))
	for i, wk := range s.cfg.Workers {
		listed[i] = listedWorker{ID: wk.ID, URL: wk.URL}
	}
	writeJSON(w, http.StatusOK, workerList{Workers: listed})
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
