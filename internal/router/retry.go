package router

import (
	"io"
	"net/http"

	"github.com/sanchezner/inference-router/internal/contract"
)

const (
	maxBodyBytes        = 8 << 20
	TypeUpstreamFailure = "upstream_failure"
)

type attempt struct {
	worker     Worker
	status     int
	header     http.Header
	body       []byte
	committed  bool
	retryable  bool
	clientGone bool
	copyErr    error
}

func (s *Server) proxyCompletion(w http.ResponseWriter, r *http.Request) {
	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, maxBodyBytes))
	if err != nil {
		if r.Context().Err() != nil {
			return
		}
		writeInvalidRequest(w, "body could not be read")
		return
	}

	id := requestID(r)
	tried := make(map[string]struct{}, len(s.cfg.Workers))
	maxAttempts := 1 + s.cfg.MaxRetries
	var last attempt
	attempts := 0

	for attempts < maxAttempts {
		worker, ok := s.chooseExcept(tried)
		if !ok {
			break
		}
		tried[worker.ID] = struct{}{}
		attempts++

		got := s.runAttempt(w, r, worker, id, body)
		if got.clientGone {
			return
		}
		if got.committed {
			s.observeAttempt(r, worker.ID, got.status, got.copyErr)
			return
		}
		s.observePrecommit(worker.ID, got)
		last = got
	}

	if attempts == 0 {
		writeUnavailable(w)
		return
	}
	// a retry that also fails is 503 even when the worker said 429
	if last.retryable && (attempts > 1 || last.status == 0) {
		writeRoutingHeaders(w, id, last.worker.ID)
		writeUnavailable(w)
		return
	}
	s.writeBuffered(w, id, last.worker.ID, last)
}

func (s *Server) chooseExcept(tried map[string]struct{}) (Worker, bool) {
	n := len(s.cfg.Workers)
	for range n {
		i := s.rr.pick()
		if !s.health.eligible(i) {
			continue
		}
		worker := s.cfg.Workers[i]
		if _, seen := tried[worker.ID]; seen {
			continue
		}
		return worker, true
	}
	return Worker{}, false
}

func (s *Server) runAttempt(w http.ResponseWriter, r *http.Request, worker Worker, id string, body []byte) attempt {
	out := attempt{worker: worker, header: make(http.Header)}
	reqCtx, stopTTFB := withClockTimeout(r.Context(), s.clk, s.cfg.Timeouts.TimeToFirstByte)
	defer stopTTFB()

	upReq, err := upstreamRequest(reqCtx, r, worker.URL, id, body)
	if err != nil {
		if r.Context().Err() != nil {
			out.clientGone = true
			return out
		}
		out.retryable = true
		return out
	}
	up, err := s.client.Do(upReq)
	if err != nil {
		if r.Context().Err() != nil {
			out.clientGone = true
			return out
		}
		out.retryable = true
		return out
	}
	defer up.Body.Close()

	out.status = up.StatusCode
	out.header = up.Header.Clone()
	if retryableStatus(up.StatusCode) {
		raw, readErr := io.ReadAll(io.LimitReader(up.Body, maxBodyBytes))
		if r.Context().Err() != nil {
			out.clientGone = true
			return out
		}
		if readErr != nil {
			out.retryable = true
			out.status = 0
			return out
		}
		out.body = raw
		out.retryable = true
		return out
	}

	copyHeaders(w.Header(), up.Header, false)
	writeRoutingHeaders(w, id, worker.ID)
	w.WriteHeader(up.StatusCode)
	if err := http.NewResponseController(w).Flush(); err != nil {
		out.committed = true
		out.clientGone = r.Context().Err() != nil
		out.copyErr = err
		return out
	}
	out.committed = true
	if eventStream(up.Header.Get("Content-Type")) {
		out.copyErr = copySSE(reqCtx, s.clk, s.cfg.Timeouts.Idle, w, up.Body, stopTTFB)
	} else {
		out.copyErr = copyRaw(reqCtx, s.clk, s.cfg.Timeouts.Idle, w, up.Body, stopTTFB)
	}
	if r.Context().Err() != nil {
		out.clientGone = true
		return out
	}
	if out.copyErr != nil && eventStream(up.Header.Get("Content-Type")) {
		writeUpstreamFailure(w)
	}
	return out
}

func (s *Server) observePrecommit(workerID string, got attempt) {
	if got.status == http.StatusTooManyRequests {
		return
	}
	s.health.fail(workerID)
}

func (s *Server) writeBuffered(w http.ResponseWriter, id, workerID string, got attempt) {
	if got.status == 0 {
		writeRoutingHeaders(w, id, workerID)
		writeUnavailable(w)
		return
	}
	copyHeaders(w.Header(), got.header, false)
	writeRoutingHeaders(w, id, workerID)
	w.WriteHeader(got.status)
	_, _ = w.Write(got.body)
}

func retryableStatus(status int) bool {
	return status == http.StatusTooManyRequests || status == http.StatusServiceUnavailable
}

func writeUpstreamFailure(w http.ResponseWriter) {
	frame, err := (contract.ErrorInfo{
		Type:    TypeUpstreamFailure,
		Message: "upstream failed",
	}).MarshalSSE()
	if err != nil {
		return
	}
	if _, err := writeAll(w, frame); err != nil {
		return
	}
	_ = http.NewResponseController(w).Flush()
}

func writeInvalidRequest(w http.ResponseWriter, msg string) {
	body, err := (contract.ErrorInfo{
		Type:    contract.TypeInvalidRequest,
		Message: msg,
	}).MarshalBody()
	if err != nil {
		panic(err)
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusBadRequest)
	_, _ = w.Write(body)
}
