package mockworker

import (
	"context"
	"io"
	"net/http"
	"strconv"
	"strings"

	"github.com/sanchezner/inference-router/internal/contract"
)

const maxBodyBytes = 8 << 20

func (w *Worker) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/completions", w.handleCompletions)
	mux.HandleFunc("GET /health", w.handleHealth)
	mux.HandleFunc("GET /stats", w.handleStats)
	if w.cfg.Hang {
		return http.HandlerFunc(func(rw http.ResponseWriter, r *http.Request) {
			<-r.Context().Done()
		})
	}
	return mux
}

func (w *Worker) handleHealth(rw http.ResponseWriter, r *http.Request) {
	var h contract.Health
	if err := w.do(r.Context(), func(s *sim) { h.Status = s.health(w.clk.Now()) }); err != nil {
		w.abandon(err)
		return
	}
	body, err := h.Marshal()
	if err != nil {
		panic(err)
	}
	writeJSON(rw, h.StatusCode(), body)
}

func (w *Worker) handleStats(rw http.ResponseWriter, r *http.Request) {
	st, err := w.Stats(r.Context())
	if err != nil {
		w.abandon(err)
		return
	}
	body, err := st.Marshal()
	if err != nil {
		panic(err)
	}
	writeJSON(rw, http.StatusOK, body)
}

func (w *Worker) handleCompletions(rw http.ResponseWriter, r *http.Request) {
	ctx := r.Context()
	raw, err := io.ReadAll(http.MaxBytesReader(rw, r.Body, maxBodyBytes))
	if err != nil {
		writeHTTPError(rw, badRequest("body could not be read: "+err.Error()))
		return
	}
	req, err := contract.ParseCompletionRequest(raw)
	if err != nil {
		writeHTTPError(rw, badRequest(err.Error()))
		return
	}
	if !req.MatchesModel(w.cfg.ModelID) {
		writeHTTPError(rw, badRequest("model "+strconv.Quote(req.Model)+" is not loaded"))
		return
	}
	if w.cfg.Reject429 {
		writeHTTPError(rw, contract.HTTPError{
			Status:        http.StatusTooManyRequests,
			Info:          contract.ErrorInfo{Type: contract.TypeQueueFull, Message: "waiting queue is full"},
			RetryAfter:    1,
			HasRetryAfter: true,
		})
		return
	}

	var sr *request
	var rejected *contract.HTTPError
	if err := w.do(ctx, func(s *sim) { sr, rejected = s.submit(req, w.clk.Now()) }); err != nil {
		w.abandon(err)
		return
	}
	if rejected != nil {
		writeHTTPError(rw, *rejected)
		return
	}

	if req.Stream {
		w.stream(ctx, rw, req, sr)
	} else {
		w.collect(ctx, rw, req, sr)
	}
}

// writes + flushes one event at a time
func (w *Worker) stream(ctx context.Context, rw http.ResponseWriter, req contract.CompletionRequest, sr *request) {
	rc := http.NewResponseController(rw)
	rw.Header().Set("Content-Type", "text/event-stream")
	rw.Header().Set("Cache-Control", "no-cache")
	rw.WriteHeader(http.StatusOK)
	if err := rc.Flush(); err != nil {
		w.cancel(sr)
		return
	}
	for {
		evs, ok := w.next(ctx, sr)
		if !ok {
			return
		}
		for _, ev := range evs {
			var frame []byte
			var err error
			if ev.err != nil {
				frame, err = ev.err.MarshalSSE()
			} else {
				frame, err = chunk(req, sr, ev).MarshalSSE()
			}
			if err != nil {
				panic(err)
			}
			if ev.final {
				frame = append(frame, contract.DoneSSE()...)
			}
			if _, err := rw.Write(frame); err != nil {
				w.cancel(sr)
				return
			}
			if err := rc.Flush(); err != nil {
				w.cancel(sr)
				return
			}
			if ev.final || ev.err != nil {
				return
			}
		}
	}
}

// waits for the whole completion then writes it as one body
func (w *Worker) collect(ctx context.Context, rw http.ResponseWriter, req contract.CompletionRequest, sr *request) {
	var text strings.Builder
	for {
		evs, ok := w.next(ctx, sr)
		if !ok {
			return
		}
		for _, ev := range evs {
			if ev.err != nil {
				panic(http.ErrAbortHandler)
			}
			text.WriteString(ev.text)
			if !ev.final {
				continue
			}
			ev.text = text.String()
			body, err := chunk(req, sr, ev).MarshalBody()
			if err != nil {
				panic(err)
			}
			writeJSON(rw, http.StatusOK, body)
			return
		}
	}
}

func (w *Worker) next(ctx context.Context, sr *request) ([]event, bool) {
	for {
		// already produced tokens belong to the client even if the worker dies
		// a select that races notify against stopped would drop them at random
		if evs := sr.out.take(); len(evs) > 0 {
			return evs, true
		}
		select {
		case <-sr.out.notify:
		case <-ctx.Done():
			if evs := sr.out.take(); len(evs) > 0 {
				return evs, true
			}
			w.cancel(sr)
			return nil, false
		case <-w.stopped:
			if evs := sr.out.take(); len(evs) > 0 {
				return evs, true
			}
			w.abandon(errStopped)
			return nil, false
		}
	}
}

func (w *Worker) cancel(sr *request) {
	_ = w.do(context.Background(), func(s *sim) { s.cancel(sr.id) })
}

func (w *Worker) abandon(err error) {
	if err == errStopped {
		panic(http.ErrAbortHandler)
	}
}

func chunk(req contract.CompletionRequest, sr *request, ev event) contract.Chunk {
	c := contract.Chunk{
		ID:      sr.id,
		Object:  contract.ObjectTextCompletion,
		Created: sr.created,
		Model:   req.Model,
		Text:    ev.text,
	}
	if ev.final {
		u := ev.usage
		c.FinishReason = contract.FinishLength
		c.Usage = &u
	}
	return c
}

func badRequest(msg string) contract.HTTPError {
	return contract.HTTPError{
		Status: http.StatusBadRequest,
		Info:   contract.ErrorInfo{Type: contract.TypeInvalidRequest, Message: msg},
	}
}

func writeHTTPError(rw http.ResponseWriter, e contract.HTTPError) {
	body, err := e.Info.MarshalBody()
	if err != nil {
		panic(err)
	}
	if e.HasRetryAfter {
		rw.Header().Set("Retry-After", strconv.Itoa(e.RetryAfter))
	}
	writeJSON(rw, e.Status, body)
}

func writeJSON(rw http.ResponseWriter, status int, body []byte) {
	rw.Header().Set("Content-Type", "application/json")
	rw.WriteHeader(status)
	_, _ = rw.Write(body)
}
