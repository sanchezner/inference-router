package router

import (
	"bufio"
	"context"
	"crypto/rand"
	"encoding/hex"
	"io"
	"mime"
	"net"
	"net/http"
	"strings"
	"time"

	"github.com/sanchezner/inference-router/internal/clock"
	"github.com/sanchezner/inference-router/internal/contract"
)

func newUpstream(clk clock.Clock, timeouts Timeouts) *http.Client {
	protocols := new(http.Protocols)
	protocols.SetHTTP1(true)
	dialer := &net.Dialer{KeepAlive: 30 * time.Second}
	return &http.Client{
		Transport: &http.Transport{
			Proxy: http.ProxyFromEnvironment,
			DialContext: func(ctx context.Context, network, addr string) (net.Conn, error) {
				ctx, stop := withClockTimeout(ctx, clk, timeouts.Connect)
				defer stop()
				return dialer.DialContext(ctx, network, addr)
			},
			DisableCompression: true,
			Protocols:          protocols,
		},
		CheckRedirect: func(*http.Request, []*http.Request) error {
			return http.ErrUseLastResponse
		},
	}
}

func (s *Server) handleCompletions(w http.ResponseWriter, r *http.Request) {
	worker, ok := s.choose()
	if !ok {
		writeUnavailable(w)
		return
	}
	id := requestID(r)
	writeRoutingHeaders(w, id, worker.ID)

	reqCtx, stopTTFB := withClockTimeout(r.Context(), s.clk, s.cfg.Timeouts.TimeToFirstByte)
	defer stopTTFB()

	upReq, err := upstreamRequest(reqCtx, r, worker.URL, id)
	if err != nil {
		if r.Context().Err() != nil {
			return
		}
		s.health.fail(worker.ID)
		writeUnavailable(w)
		return
	}
	up, err := s.client.Do(upReq)
	if err != nil {
		if r.Context().Err() != nil {
			return
		}
		s.health.fail(worker.ID)
		writeUnavailable(w)
		return
	}
	defer up.Body.Close()

	copyHeaders(w.Header(), up.Header, false)
	writeRoutingHeaders(w, id, worker.ID)
	w.WriteHeader(up.StatusCode)
	if err := http.NewResponseController(w).Flush(); err != nil {
		return
	}
	var copyErr error
	if eventStream(up.Header.Get("Content-Type")) {
		copyErr = copySSE(reqCtx, s.clk, s.cfg.Timeouts.Idle, w, up.Body, stopTTFB)
	} else {
		copyErr = copyRaw(reqCtx, s.clk, s.cfg.Timeouts.Idle, w, up.Body, stopTTFB)
	}
	s.observeAttempt(r, worker.ID, up.StatusCode, copyErr)
}

func (s *Server) choose() (Worker, bool) {
	n := len(s.cfg.Workers)
	for range n {
		i := s.rr.pick()
		if s.health.eligible(i) {
			return s.cfg.Workers[i], true
		}
	}
	return Worker{}, false
}

func (s *Server) observeAttempt(r *http.Request, workerID string, status int, copyErr error) {
	if r.Context().Err() != nil {
		return
	}
	if status == http.StatusTooManyRequests {
		return
	}
	if status == http.StatusServiceUnavailable || copyErr != nil {
		s.health.fail(workerID)
		return
	}
	s.health.succeed(workerID)
}

func requestID(r *http.Request) string {
	id := r.Header.Get("X-Request-Id")
	if id == "" || strings.ContainsAny(id, "\x00\r\n") {
		return newRequestID()
	}
	return id
}

func newRequestID() string {
	var b [16]byte
	if _, err := rand.Read(b[:]); err != nil {
		panic("request id: " + err.Error())
	}
	return hex.EncodeToString(b[:])
}

func writeRoutingHeaders(w http.ResponseWriter, id, workerID string) {
	h := w.Header()
	h.Set("X-Request-Id", id)
	h.Set("X-Routed-To", workerID)
	h.Set("X-Routing-Reason", PolicyRoundRobin)
}

func upstreamRequest(ctx context.Context, in *http.Request, workerURL, id string) (*http.Request, error) {
	target := strings.TrimRight(workerURL, "/") + "/v1/completions"
	out, err := http.NewRequestWithContext(ctx, http.MethodPost, target, in.Body)
	if err != nil {
		return nil, err
	}
	out.ContentLength = in.ContentLength
	copyHeaders(out.Header, in.Header, true)
	out.Header.Set("X-Request-Id", id)
	if out.Header.Get("Content-Type") == "" {
		out.Header.Set("Content-Type", "application/json")
	}
	return out, nil
}

func copyHeaders(dst, src http.Header, request bool) {
	skip := hop(src)
	skip["Content-Length"] = struct{}{}
	if request {
		skip["Host"] = struct{}{}
	}
	for k, vs := range src {
		if _, ok := skip[k]; ok {
			continue
		}
		for _, v := range vs {
			dst.Add(k, v)
		}
	}
}

func hop(h http.Header) map[string]struct{} {
	skip := map[string]struct{}{
		"Connection":          {},
		"Keep-Alive":          {},
		"Proxy-Authenticate":  {},
		"Proxy-Authorization": {},
		"Proxy-Connection":    {},
		"Te":                  {},
		"Trailer":             {},
		"Transfer-Encoding":   {},
		"Upgrade":             {},
	}
	for _, field := range h.Values("Connection") {
		for _, name := range strings.Split(field, ",") {
			name = strings.TrimSpace(name)
			if name == "" {
				continue
			}
			skip[http.CanonicalHeaderKey(name)] = struct{}{}
		}
	}
	return skip
}

func eventStream(v string) bool {
	mt, _, err := mime.ParseMediaType(v)
	return err == nil && mt == "text/event-stream"
}

func copySSE(ctx context.Context, clk clock.Clock, idle time.Duration, dst http.ResponseWriter, src io.Reader, stopTTFB func()) error {
	rc := http.NewResponseController(dst)
	in := bufio.NewReader(src)
	closeSrc := closerFunc(src)
	first := true
	for {
		var frame []byte
		var err error
		read := func() ([]byte, error) { return readEventFrame(ctx, in) }
		if first {
			frame, err = watchCtx(ctx, closeSrc, read)
		} else {
			frame, err = watchIdle(ctx, clk, idle, closeSrc, read)
		}
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
		}
		if first {
			stopTTFB()
			first = false
		}
		if _, err := writeAll(dst, frame); err != nil {
			return err
		}
		if err := rc.Flush(); err != nil {
			return err
		}
	}
}

func copyRaw(ctx context.Context, clk clock.Clock, idle time.Duration, dst io.Writer, src io.Reader, stopTTFB func()) error {
	closeSrc := closerFunc(src)
	buf := make([]byte, 32<<10)
	sawByte := false
	for {
		read := func() (int, error) { return src.Read(buf) }
		var n int
		var err error
		if !sawByte {
			n, err = watchCtx(ctx, closeSrc, read)
		} else {
			n, err = watchIdle(ctx, clk, idle, closeSrc, read)
		}
		if n > 0 {
			if !sawByte {
				sawByte = true
				stopTTFB()
			}
			if _, werr := writeAll(dst, buf[:n]); werr != nil {
				return werr
			}
		}
		if err == io.EOF {
			if !sawByte {
				stopTTFB()
			}
			return nil
		}
		if err != nil {
			return err
		}
	}
}

func readEventFrame(ctx context.Context, r *bufio.Reader) ([]byte, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	var frame []byte
	for {
		line, err := readLineBytes(r)
		if len(line) > 0 {
			frame = append(frame, line...)
		}
		if err != nil {
			if err == io.EOF && len(frame) == 0 {
				return nil, io.EOF
			}
			if err == io.EOF {
				return nil, io.ErrUnexpectedEOF
			}
			return nil, err
		}
		if blankLine(line) {
			return frame, nil
		}
		if err := ctx.Err(); err != nil {
			return nil, err
		}
	}
}

func readLineBytes(r *bufio.Reader) ([]byte, error) {
	var out []byte
	for {
		frag, err := r.ReadSlice('\n')
		out = append(out, frag...)
		if err != bufio.ErrBufferFull {
			return out, err
		}
	}
}

func blankLine(line []byte) bool {
	return (len(line) == 1 && line[0] == '\n') || (len(line) == 2 && line[0] == '\r' && line[1] == '\n')
}

func writeAll(w io.Writer, p []byte) (int, error) {
	n, err := w.Write(p)
	if err == nil && n != len(p) {
		err = io.ErrShortWrite
	}
	return n, err
}

func writeUnavailable(w http.ResponseWriter) {
	body, err := (contract.ErrorInfo{
		Type:    contract.TypeUnavailable,
		Message: "worker is unreachable",
	}).MarshalBody()
	if err != nil {
		panic(err)
	}
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Retry-After", "1")
	w.WriteHeader(http.StatusServiceUnavailable)
	_, _ = w.Write(body)
}
