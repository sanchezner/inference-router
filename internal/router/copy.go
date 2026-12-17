package router

import (
	"bufio"
	"context"
	"io"
	"mime"
	"net"
	"net/http"
	"strings"
	"time"

	"github.com/sanchezner/inference-router/internal/contract"
)

func newUpstream() *http.Client {
	protocols := new(http.Protocols)
	protocols.SetHTTP1(true)
	return &http.Client{
		Transport: &http.Transport{
			Proxy: http.ProxyFromEnvironment,
			DialContext: (&net.Dialer{
				KeepAlive: 30 * time.Second,
			}).DialContext,
			DisableCompression: true,
			Protocols:          protocols,
		},
		CheckRedirect: func(*http.Request, []*http.Request) error {
			return http.ErrUseLastResponse
		},
	}
}

func (s *Server) handleCompletions(w http.ResponseWriter, r *http.Request) {
	worker := s.cfg.Workers[s.rr.pick()]
	upReq, err := upstreamRequest(r, worker.URL)
	if err != nil {
		writeUnavailable(w)
		return
	}
	up, err := s.client.Do(upReq)
	if err != nil {
		if r.Context().Err() != nil {
			return
		}
		writeUnavailable(w)
		return
	}
	defer up.Body.Close()

	copyHeaders(w.Header(), up.Header, false)
	w.WriteHeader(up.StatusCode)
	if err := http.NewResponseController(w).Flush(); err != nil {
		return
	}
	if eventStream(up.Header.Get("Content-Type")) {
		_ = copySSE(r.Context(), w, up.Body)
		return
	}
	_, _ = io.Copy(w, up.Body)
}

func upstreamRequest(in *http.Request, workerURL string) (*http.Request, error) {
	target := strings.TrimRight(workerURL, "/") + "/v1/completions"
	out, err := http.NewRequestWithContext(in.Context(), http.MethodPost, target, in.Body)
	if err != nil {
		return nil, err
	}
	out.ContentLength = in.ContentLength
	copyHeaders(out.Header, in.Header, true)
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

func copySSE(ctx context.Context, dst http.ResponseWriter, src io.Reader) error {
	rc := http.NewResponseController(dst)
	in := bufio.NewReader(src)
	for {
		frame, err := readEventFrame(ctx, in)
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
		}
		if _, err := writeAll(dst, frame); err != nil {
			return err
		}
		if err := rc.Flush(); err != nil {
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
