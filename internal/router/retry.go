package router

import (
	"io"
	"net/http"

	"github.com/sanchezner/inference-router/internal/contract"
	"github.com/sanchezner/inference-router/internal/prefixindex"
)

const (
	maxBodyBytes        = 8 << 20
	TypeUpstreamFailure = "upstream_failure"
)

type attempt struct {
	worker       Worker
	status       int
	header       http.Header
	body         []byte
	committed    bool
	retryable    bool
	clientGone   bool
	copyErr      error
	usage        *contract.Usage
	prefixChunks int
	reportPrefix bool
}

func (s *Server) proxyCompletion(w http.ResponseWriter, r *http.Request, id string, tr *reqTrace) {
	outcome := "failed"
	defer func() { tr.finish(outcome) }()

	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, maxBodyBytes))
	if err != nil {
		if r.Context().Err() != nil {
			outcome = "client_gone"
			return
		}
		writeInvalidRequest(w, "body could not be read")
		return
	}

	if !s.stats.enter(s.cfg.MaxInflight) {
		s.obs.shed.WithLabelValues(shedGlobalCap).Inc()
		outcome = "shed"
		writeUnavailable(w)
		return
	}
	defer s.stats.leave()

	tried := make(map[string]struct{}, len(s.cfg.Workers))
	maxAttempts := 1 + s.cfg.MaxRetries
	var last attempt
	attempts := 0
	reason := s.policy.reason()
	reportPrefix := s.cfg.Policy == PolicyPrefixAware
	text, feat := completionFeatures(body, s.cfg.Prefix.HashChars)

	var refused refusal
	for attempts < maxAttempts {
		var hits map[string]int
		if text != "" && s.cfg.Policy == PolicyPrefixAware {
			hits = s.prefix.Lookup(text, s.clk.Now())
		}
		worker, idx, scores, full, ok := s.chooseExcept(tried, hits, feat)
		if full.reason != "" {
			refused = full
		}
		if !ok {
			break
		}
		tried[worker.ID] = struct{}{}
		if !s.stats.tryBegin(idx, s.cfg.MaxInflightPerWorker) {
			refused.reason = shedWorkerCap // lost slot to concurrent request (not an attempt)
			continue
		}
		attempts++
		tr.noteRoute(worker.ID, reason, attempts, scores)
		predicted := 0
		if hits != nil {
			predicted = hits[worker.ID]
		}
		if text != "" && s.cfg.Policy == PolicyPrefixAware {
			s.prefix.Note(worker.ID, text, s.clk.Now())
		}

		got := s.runAttempt(w, r, worker, id, reason, body, predicted, reportPrefix)
		s.stats.end(idx)
		if got.usage != nil && s.cfg.Policy == PolicyPrefixAware {
			s.prefix.Feedback(worker.ID, predicted, got.usage.PromptTokensDetails.CachedTokens)
		}
		if got.clientGone {
			outcome = "client_gone"
			return
		}
		if got.committed {
			s.observeAttempt(r, worker.ID, got.status, got.copyErr)
			if got.copyErr != nil {
				tr.noteUpstreamError()
				outcome = "failed"
			} else {
				outcome = "finished"
			}
			return
		}
		tr.noteUpstreamError()
		s.observePrecommit(worker.ID, got)
		last = got
	}

	if attempts == 0 {
		if refused.reason != "" {
			s.obs.shed.WithLabelValues(refused.reason).Inc()
			outcome = "shed"
			writeShed(w, refused.wait)
			return
		}
		writeUnavailable(w)
		return
	}
	// every remaining worker rejected or failed; 503 even when the last worker said 429
	if last.retryable {
		writeRoutingHeaders(w, id, last.worker.ID, reason)
		writePrefixChunks(w, last.prefixChunks, last.reportPrefix)
		writeUnavailable(w)
		return
	}
	s.writeBuffered(w, id, last.worker.ID, reason, last)
	if last.status >= 200 && last.status < 400 {
		outcome = "finished"
	}
}

func (s *Server) chooseExcept(tried map[string]struct{}, hits map[string]int, feat Features) (Worker, int, []scoreLine, refusal, bool) {
	ids := make([]string, len(s.cfg.Workers))
	eligible := make([]bool, len(s.cfg.Workers))
	for i, w := range s.cfg.Workers {
		ids[i] = w.ID
		_, seen := tried[w.ID]
		eligible[i] = s.health.eligible(i) && !seen
	}
	snaps := s.stats.snapshots(ids, eligible)
	for i := range snaps {
		snaps[i].PrefixChunks = hits[snaps[i].ID]
	}
	full := s.admit(snaps)
	scores := candidateScores(snaps, s.cfg.Load)
	i, ok := s.policy.choose(snaps, feat)
	if !ok {
		return Worker{}, 0, scores, full, false
	}
	return s.cfg.Workers[i], i, scores, full, true
}

func completionFeatures(body []byte, hashChars int) (string, Features) {
	req, err := contract.ParseCompletionRequest(body)
	if err != nil {
		return "", Features{}
	}
	text := prefixindex.NormalizeCompletion(req.Prompt)
	return text, Features{HasText: true, HashKey: prefixindex.HashPrefix(text, hashChars)}
}

func (s *Server) runAttempt(w http.ResponseWriter, r *http.Request, worker Worker, id, reason string, body []byte, predicted int, reportPrefix bool) attempt {
	out := attempt{
		worker:       worker,
		header:       make(http.Header),
		prefixChunks: predicted,
		reportPrefix: reportPrefix,
	}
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
	writeRoutingHeaders(w, id, worker.ID, reason)
	writePrefixChunks(w, out.prefixChunks, out.reportPrefix)
	w.WriteHeader(up.StatusCode)
	if err := http.NewResponseController(w).Flush(); err != nil {
		out.committed = true
		out.clientGone = r.Context().Err() != nil
		out.copyErr = err
		return out
	}
	out.committed = true
	if eventStream(up.Header.Get("Content-Type")) {
		out.usage, out.copyErr = copySSE(reqCtx, s.clk, s.cfg.Timeouts.Idle, w, up.Body, stopTTFB)
	} else {
		out.usage, out.copyErr = copyRaw(reqCtx, s.clk, s.cfg.Timeouts.Idle, w, up.Body, stopTTFB)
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

func (s *Server) writeBuffered(w http.ResponseWriter, id, workerID, reason string, got attempt) {
	if got.status == 0 {
		writeRoutingHeaders(w, id, workerID, reason)
		writePrefixChunks(w, got.prefixChunks, got.reportPrefix)
		writeUnavailable(w)
		return
	}
	copyHeaders(w.Header(), got.header, false)
	writeRoutingHeaders(w, id, workerID, reason)
	writePrefixChunks(w, got.prefixChunks, got.reportPrefix)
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
