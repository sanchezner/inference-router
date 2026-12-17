package router

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/sanchezner/inference-router/internal/clock"
	"github.com/sanchezner/inference-router/internal/contract"
	"github.com/sanchezner/inference-router/internal/mockworker"
)

func TestCopyFlushesEachEvent(t *testing.T) {
	frames := []string{sseFrame(t, "one"), sseFrame(t, "two"), sseFrame(t, "three")}
	dst := &flushBody{snaps: make(chan string)}
	errc := make(chan error, 1)
	go func() {
		errc <- copySSE(context.Background(), dst, strings.NewReader(strings.Join(frames, "")))
	}()

	var body string
	for i := range frames {
		select {
		case body = <-dst.snaps:
		case err := <-errc:
			t.Fatalf("copy ended at event %d: %v", i, err)
		case <-time.After(5 * time.Second):
			t.Fatalf("event %d was not flushed", i)
		}
		want := strings.Join(frames[:i+1], "")
		if body != want {
			t.Fatalf("after event %d, body = %q, want %q", i, body, want)
		}
	}
	select {
	case err := <-errc:
		if err != nil {
			t.Fatal(err)
		}
	case <-dst.snaps:
		t.Fatal("flushed after the body ended")
	case <-time.After(5 * time.Second):
		t.Fatal("copy did not finish")
	}
}

func TestResponseHopHeadersAreDropped(t *testing.T) {
	src := http.Header{}
	src.Set("Content-Type", "text/event-stream")
	src.Set("Cache-Control", "no-cache")
	src.Set("Content-Length", "10")
	src.Set("Transfer-Encoding", "chunked")
	src.Set("X-Foo", "bar")
	src.Add("Connection", "close, x-foo")
	dst := http.Header{}
	copyHeaders(dst, src, false)
	if dst.Get("Content-Type") != "text/event-stream" || dst.Get("Cache-Control") != "no-cache" {
		t.Fatalf("kept headers = %v", dst)
	}
	if dst.Get("Transfer-Encoding") != "" || dst.Get("Connection") != "" || dst.Get("X-Foo") != "" || dst.Get("Content-Length") != "" {
		t.Fatalf("hop headers leaked: %v", dst)
	}
}

func TestProxiedCompletionMatchesTheWorker(t *testing.T) {
	shots := make(chan upstreamShot, 1)
	lw := startWorker(t, testWorkerConfig(), func(w *mockworker.Worker) http.Handler {
		next := w.Handler()
		return http.HandlerFunc(func(rw http.ResponseWriter, r *http.Request) {
			cw := &captured{ResponseWriter: rw}
			next.ServeHTTP(cw, r)
			shots <- upstreamShot{
				status: cw.status,
				header: cw.Header().Clone(),
				body:   bytes.Clone(cw.body.Bytes()),
			}
		})
	})
	lw.drive()
	rt := httptest.NewServer(mustServer(t, configFor(t, lw.srv.URL)).Handler())
	t.Cleanup(rt.Close)

	bad := postJSON(t, rt.URL+"/v1/completions", `{"model":"nope","prompt":"hi","max_tokens":1,"stream":true}`)
	badBody := mustBody(t, bad)
	badShot := awaitShot(t, shots)
	assertSameResponse(t, bad, badBody, badShot)
	if _, err := contract.ParseHTTPError(bad.StatusCode, badBody, bad.Header.Get("Retry-After")); err != nil {
		t.Fatal(err)
	}

	stream := postJSON(t, rt.URL+"/v1/completions", completionBody(t, true))
	streamBody := mustBody(t, stream)
	streamShot := awaitShot(t, shots)
	assertSameResponse(t, stream, streamBody, streamShot)
	evs := parseEvents(t, streamBody)
	if len(evs) != 4 || evs[3].Kind != contract.KindDone {
		t.Fatalf("events = %+v", evs)
	}
	for i := range 3 {
		if evs[i].Kind != contract.KindChunk || evs[i].Chunk.IsFinal() != (i == 2) {
			t.Fatalf("event %d = %+v", i, evs[i])
		}
	}

	once := postJSON(t, rt.URL+"/v1/completions", completionBody(t, false))
	onceBody := mustBody(t, once)
	onceShot := awaitShot(t, shots)
	assertSameResponse(t, once, onceBody, onceShot)
	if _, err := contract.ParseFinalChunk(onceBody); err != nil {
		t.Fatalf("body %s: %v", onceBody, err)
	}
}

func TestStreamArrivesOneEventAtATime(t *testing.T) {
	lw := startWorker(t, testWorkerConfig(), nil)
	rt := httptest.NewServer(mustServer(t, configFor(t, lw.srv.URL)).Handler())
	t.Cleanup(rt.Close)

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	t.Cleanup(cancel)
	resp := postWhenReady(t, ctx, rt.URL+"/v1/completions", completionBody(t, true))
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(resp.Body)
		t.Fatalf("status %d body %s", resp.StatusCode, b)
	}
	if ct := resp.Header.Get("Content-Type"); ct != "text/event-stream" {
		t.Fatalf("content-type %q", ct)
	}

	events, errs := readEvents(ctx, resp.Body)
	quiet := func() {
		t.Helper()
		select {
		case ev := <-events:
			t.Fatalf("event arrived before the clock advanced: %+v", ev)
		default:
		}
	}
	recv := func() contract.Event {
		t.Helper()
		select {
		case ev := <-events:
			return ev
		case err := <-errs:
			t.Fatal(err)
		case <-time.After(5 * time.Second):
			t.Fatal("timed out waiting for an event")
		}
		return contract.Event{}
	}

	quiet()
	for i := range 2 {
		lw.step()
		ev := recv()
		if ev.Kind != contract.KindChunk || ev.Chunk.IsFinal() {
			t.Fatalf("event %d = %+v", i, ev)
		}
		quiet()
	}
	lw.step()
	ev := recv()
	if ev.Kind != contract.KindChunk || !ev.Chunk.IsFinal() {
		t.Fatalf("final = %+v", ev)
	}
	ev = recv()
	if ev.Kind != contract.KindDone {
		t.Fatalf("after the final chunk = %+v, want [DONE]", ev)
	}
}

func TestCompletionsAlternateAcrossWorkers(t *testing.T) {
	var mu sync.Mutex
	var got []string
	record := func(id string) func(*mockworker.Worker) http.Handler {
		return func(w *mockworker.Worker) http.Handler {
			next := w.Handler()
			return http.HandlerFunc(func(rw http.ResponseWriter, r *http.Request) {
				if r.URL.Path == "/v1/completions" {
					mu.Lock()
					got = append(got, id)
					mu.Unlock()
				}
				next.ServeHTTP(rw, r)
			})
		}
	}
	a := startWorker(t, testWorkerConfig(), record("a"))
	b := startWorker(t, testWorkerConfig(), record("b"))
	a.drive()
	b.drive()
	rt := httptest.NewServer(mustServer(t, configFor(t, a.srv.URL, b.srv.URL)).Handler())
	t.Cleanup(rt.Close)

	for _, path := range []string{"/health", "/admin/workers"} {
		resp, err := rt.Client().Get(rt.URL + path)
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
	}

	for i, stream := range []bool{false, true, false, true} {
		resp := postJSON(t, rt.URL+"/v1/completions", completionBody(t, stream))
		body := mustBody(t, resp)
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("request %d status %d body %s", i, resp.StatusCode, body)
		}
		if v := resp.Header.Get("X-Routed-To"); v != "" {
			t.Fatalf("X-Routed-To = %q", v)
		}
	}
	want := []string{"a", "b", "a", "b"}
	if len(got) != len(want) {
		t.Fatalf("workers = %v", got)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("workers = %v, want %v", got, want)
		}
	}
}

func TestUnreachableWorkerStillTakesItsTurn(t *testing.T) {
	live := startWorker(t, testWorkerConfig(), nil)
	live.drive()
	down := httptest.NewServer(http.NotFoundHandler())
	closed := down.URL
	down.Close()
	rt := httptest.NewServer(mustServer(t, configFor(t, live.srv.URL, closed)).Handler())
	t.Cleanup(rt.Close)

	for i := range 4 {
		resp := postJSON(t, rt.URL+"/v1/completions", completionBody(t, false))
		body := mustBody(t, resp)
		if i%2 == 0 {
			if resp.StatusCode != http.StatusOK {
				t.Fatalf("request %d status %d body %s", i, resp.StatusCode, body)
			}
			continue
		}
		if _, err := contract.ParseHTTPError(resp.StatusCode, body, resp.Header.Get("Retry-After")); err != nil {
			t.Fatalf("request %d status %d body %s: %v", i, resp.StatusCode, body, err)
		}
	}
}

func TestUnreachableWorkerReturnsUnavailable(t *testing.T) {
	down := httptest.NewServer(http.NotFoundHandler())
	u := down.URL
	down.Close()
	rt := httptest.NewServer(mustServer(t, configFor(t, u)).Handler())
	t.Cleanup(rt.Close)

	resp := postJSON(t, rt.URL+"/v1/completions", completionBody(t, true))
	body := mustBody(t, resp)
	if _, err := contract.ParseHTTPError(resp.StatusCode, body, resp.Header.Get("Retry-After")); err != nil {
		t.Fatalf("status %d body %s: %v", resp.StatusCode, body, err)
	}
}

type upstreamShot struct {
	status int
	header http.Header
	body   []byte
}

type captured struct {
	http.ResponseWriter
	status int
	body   bytes.Buffer
}

func (c *captured) WriteHeader(code int) {
	if c.status != 0 {
		return
	}
	c.status = code
	c.ResponseWriter.WriteHeader(code)
}

func (c *captured) Write(p []byte) (int, error) {
	if c.status == 0 {
		c.WriteHeader(http.StatusOK)
	}
	n, err := c.ResponseWriter.Write(p)
	c.body.Write(p[:n])
	return n, err
}

func (c *captured) Flush() {
	if f, ok := c.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}

func (c *captured) Unwrap() http.ResponseWriter { return c.ResponseWriter }

type flushBody struct {
	buf   bytes.Buffer
	snaps chan string
}

func (f *flushBody) Header() http.Header         { return http.Header{} }
func (f *flushBody) WriteHeader(int)             {}
func (f *flushBody) Write(p []byte) (int, error) { return f.buf.Write(p) }
func (f *flushBody) Flush()                      { f.snaps <- f.buf.String() }

type liveWorker struct {
	t      *testing.T
	clk    *clock.Fake
	srv    *httptest.Server
	ctx    context.Context
	cancel context.CancelFunc
	done   chan error
	wg     sync.WaitGroup
}

func startWorker(t *testing.T, cfg mockworker.Config, wrap func(*mockworker.Worker) http.Handler) *liveWorker {
	t.Helper()
	clk := clock.NewFake(time.Unix(1_700_000_000, 0))
	w, err := mockworker.New(cfg, clk)
	if err != nil {
		t.Fatal(err)
	}
	h := w.Handler()
	if wrap != nil {
		h = wrap(w)
	}
	ctx, cancel := context.WithCancel(context.Background())
	lw := &liveWorker{
		t:      t,
		clk:    clk,
		srv:    httptest.NewServer(h),
		ctx:    ctx,
		cancel: cancel,
		done:   make(chan error, 1),
	}
	go func() { lw.done <- w.Run(ctx) }()
	t.Cleanup(func() {
		cancel()
		<-lw.done
		lw.wg.Wait()
		lw.srv.Close()
	})
	return lw
}

func (lw *liveWorker) drive() {
	lw.wg.Add(1)
	go func() {
		defer lw.wg.Done()
		for lw.clk.BlockUntil(lw.ctx, 1) == nil {
			lw.clk.Advance(time.Hour)
		}
	}()
}

func (lw *liveWorker) step() {
	lw.t.Helper()
	ctx, cancel := context.WithTimeout(lw.ctx, 5*time.Second)
	defer cancel()
	if err := lw.clk.BlockUntil(ctx, 1); err != nil {
		lw.t.Fatal(err)
	}
	lw.clk.Advance(time.Hour)
}

func testWorkerConfig() mockworker.Config {
	cfg := mockworker.DefaultConfig()
	cfg.Seed = 1
	cfg.PrefillPerUncachedToken = time.Millisecond
	cfg.DecodeBase = time.Millisecond
	cfg.DecodePerRunningSeq = 0
	return cfg
}

func configFor(t *testing.T, urls ...string) Config {
	t.Helper()
	workers := make([]string, len(urls))
	for i, u := range urls {
		quoted, err := json.Marshal(u)
		if err != nil {
			t.Fatal(err)
		}
		workers[i] = fmt.Sprintf(`{"id":"w%d","url":%s}`, i, quoted)
	}
	body := `{"workers":[` + strings.Join(workers, ",") + `],"timeouts":{"connect":"1s","time_to_first_byte":"5s","idle":"30s"},"policy":"roundrobin"}`
	cfg, err := Parse([]byte(body))
	if err != nil {
		t.Fatal(err)
	}
	return cfg
}

func completionBody(t *testing.T, stream bool) string {
	t.Helper()
	b, err := json.Marshal(map[string]any{
		"model": "mock", "prompt": "hi", "max_tokens": 3, "stream": stream,
	})
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func sseFrame(t *testing.T, text string) string {
	t.Helper()
	b, err := (contract.Chunk{
		ID: "cmpl-1", Object: contract.ObjectTextCompletion, Created: 1, Model: "mock", Text: text,
	}).MarshalSSE()
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func postJSON(t *testing.T, url, body string) *http.Response {
	t.Helper()
	resp, err := http.Post(url, "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	return resp
}

func postWhenReady(t *testing.T, ctx context.Context, url, body string) *http.Response {
	t.Helper()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Content-Type", "application/json")
	type result struct {
		resp *http.Response
		err  error
	}
	got := make(chan result, 1)
	go func() {
		resp, err := http.DefaultClient.Do(req)
		got <- result{resp, err}
	}()
	select {
	case res := <-got:
		if res.err != nil {
			t.Fatal(res.err)
		}
		return res.resp
	case <-time.After(5 * time.Second):
		t.Fatal("headers did not arrive before the first token")
	}
	return nil
}

func mustBody(t *testing.T, resp *http.Response) []byte {
	t.Helper()
	defer resp.Body.Close()
	b, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func awaitShot(t *testing.T, shots <-chan upstreamShot) upstreamShot {
	t.Helper()
	select {
	case shot := <-shots:
		return shot
	case <-time.After(5 * time.Second):
		t.Fatal("worker was not called")
	}
	return upstreamShot{}
}

func assertSameResponse(t *testing.T, resp *http.Response, body []byte, shot upstreamShot) {
	t.Helper()
	if resp.StatusCode != shot.status {
		t.Fatalf("status client=%d worker=%d body %s", resp.StatusCode, shot.status, body)
	}
	if !bytes.Equal(body, shot.body) {
		t.Fatalf("body\nclient %q\nworker %q", body, shot.body)
	}
	for _, k := range []string{"Content-Type", "Cache-Control", "Retry-After"} {
		if resp.Header.Get(k) != shot.header.Get(k) {
			t.Fatalf("%s client=%q worker=%q", k, resp.Header.Get(k), shot.header.Get(k))
		}
	}
	for _, k := range []string{"X-Request-Id", "X-Routed-To", "X-Routing-Reason"} {
		if v := resp.Header.Get(k); v != "" {
			t.Fatalf("%s = %q", k, v)
		}
	}
}

func parseEvents(t *testing.T, body []byte) []contract.Event {
	t.Helper()
	r := bufio.NewReader(bytes.NewReader(body))
	var out []contract.Event
	for {
		ev, err := contract.ReadEvent(context.Background(), r)
		if err == io.EOF {
			return out
		}
		if err != nil {
			t.Fatalf("event: %v body %s", err, body)
		}
		out = append(out, ev)
	}
}

func readEvents(ctx context.Context, body io.Reader) (<-chan contract.Event, <-chan error) {
	events := make(chan contract.Event)
	errs := make(chan error, 1)
	go func() {
		r := bufio.NewReader(body)
		for {
			ev, err := contract.ReadEvent(ctx, r)
			if err != nil {
				errs <- err
				return
			}
			events <- ev
		}
	}()
	return events, errs
}
