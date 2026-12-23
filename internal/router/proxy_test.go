package router

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"runtime"
	"strings"
	"sync"
	"syscall"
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
		_, err := copySSE(context.Background(), clock.System{}, time.Hour, dst, strings.NewReader(strings.Join(frames, "")), func() {})
		errc <- err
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
		assertRouting(t, resp, []string{"w0", "w1", "w0", "w1"}[i], "")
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
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("request %d status %d body %s", i, resp.StatusCode, body)
		}
		assertRouting(t, resp, "w0", "")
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
	assertRouting(t, resp, "w0", "")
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
	return configWith(t, time.Second, 5*time.Second, 30*time.Second, urls...)
}

func configWith(t *testing.T, connect, ttfb, idle time.Duration, urls ...string) Config {
	t.Helper()
	workers := make([]string, len(urls))
	for i, u := range urls {
		quoted, err := json.Marshal(u)
		if err != nil {
			t.Fatal(err)
		}
		workers[i] = fmt.Sprintf(`{"id":"w%d","url":%s}`, i, quoted)
	}
	body := fmt.Sprintf(
		`{"workers":[%s],"timeouts":{"connect":%q,"time_to_first_byte":%q,"idle":%q},"health":{"interval":"1h","failures_to_eject":3,"successes_to_reinstate":2,"backoff":"5s"},"policy":"roundrobin"}`,
		strings.Join(workers, ","), connect.String(), ttfb.String(), idle.String(),
	)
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
	assertRouting(t, resp, "w0", "")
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

func TestBlockedUpstreamReadReturnsOnCancel(t *testing.T) {
	pr, pw := io.Pipe()
	t.Cleanup(func() {
		pr.Close()
		pw.Close()
	})
	clk := clock.NewFake(time.Unix(1_700_000_000, 0))
	ctx, cancel := context.WithCancel(context.Background())
	dst := &flushBody{snaps: make(chan string)}
	errc := make(chan error, 1)
	go func() {
		_, err := pw.Write([]byte(sseFrame(t, "one")))
		if err != nil {
			errc <- err
		}
	}()
	go func() {
		_, err := copySSE(ctx, clk, time.Hour, dst, pr, func() {})
		errc <- err
	}()

	select {
	case <-dst.snaps:
	case err := <-errc:
		t.Fatalf("copy ended before the first event: %v", err)
	case <-time.After(5 * time.Second):
		t.Fatal("first event was not flushed")
	}
	waitCtx, waitCancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer waitCancel()
	if err := clk.BlockUntil(waitCtx, 1); err != nil {
		t.Fatal(err)
	}
	cancel()
	select {
	case err := <-errc:
		if err == nil {
			t.Fatal("blocked read returned a clean end")
		}
	case <-time.After(5 * time.Second):
		t.Fatal("blocked read did not return")
	}
}

func TestClientCancelReturnsCapacity(t *testing.T) {
	for _, stream := range []bool{false, true} {
		t.Run(fmt.Sprintf("stream=%v", stream), func(t *testing.T) {
			lw := startWorker(t, testWorkerConfig(), nil)
			rt := httptest.NewServer(mustServer(t, configWith(t, time.Hour, time.Hour, time.Hour, lw.srv.URL)).Handler())
			t.Cleanup(rt.Close)

			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			req, err := http.NewRequestWithContext(ctx, http.MethodPost, rt.URL+"/v1/completions", strings.NewReader(completionBody(t, stream)))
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

			if stream {
				select {
				case res := <-got:
					if res.err != nil {
						t.Fatal(res.err)
					}
					if res.resp.StatusCode != http.StatusOK {
						b, _ := io.ReadAll(res.resp.Body)
						res.resp.Body.Close()
						t.Fatalf("status %d body %s", res.resp.StatusCode, b)
					}
					assertRouting(t, res.resp, "w0", "")
					go func() {
						_, err := io.Copy(io.Discard, res.resp.Body)
						res.resp.Body.Close()
						got <- result{err: err}
					}()
				case <-time.After(5 * time.Second):
					t.Fatal("headers did not arrive")
				}
			}

			before := waitMockStats(t, lw.srv.URL, func(st contract.Stats) bool {
				return st.BlocksFree < st.BlocksTotal
			})
			cancel()
			select {
			case res := <-got:
				if stream && res.err == nil && res.resp != nil && res.resp.Body != nil {
					t.Fatal("stream body read returned without an error after cancel")
				}
				if !stream && res.err == nil {
					res.resp.Body.Close()
					t.Fatal("non-stream completed after cancel")
				}
			case <-time.After(5 * time.Second):
				t.Fatal("client did not return after cancel")
			}
			after := waitMockStats(t, lw.srv.URL, func(st contract.Stats) bool {
				return st.Idle() && st.Counters.RequestsAborted > before.Counters.RequestsAborted
			})
			if after.BlocksFree != after.BlocksTotal || after.RequestsRunning != 0 || after.RequestsWaiting != 0 {
				t.Fatalf("after cancel: %+v", after)
			}
		})
	}
}

func TestCancelSpendsTheTurn(t *testing.T) {
	var mu sync.Mutex
	var hits []string
	wrap := func(id string) func(*mockworker.Worker) http.Handler {
		return func(w *mockworker.Worker) http.Handler {
			next := w.Handler()
			return http.HandlerFunc(func(rw http.ResponseWriter, r *http.Request) {
				if r.URL.Path == "/v1/completions" {
					mu.Lock()
					hits = append(hits, id)
					mu.Unlock()
				}
				next.ServeHTTP(rw, r)
			})
		}
	}
	a := startWorker(t, testWorkerConfig(), wrap("w0"))
	b := startWorker(t, testWorkerConfig(), wrap("w1"))
	b.drive()
	rt := httptest.NewServer(mustServer(t, configWith(t, time.Hour, time.Hour, time.Hour, a.srv.URL, b.srv.URL)).Handler())
	t.Cleanup(rt.Close)

	ctx, cancel := context.WithCancel(context.Background())
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, rt.URL+"/v1/completions", strings.NewReader(completionBody(t, true)))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Content-Type", "application/json")
	go func() {
		resp, err := http.DefaultClient.Do(req)
		if err == nil {
			resp.Body.Close()
		}
	}()
	waitMockStats(t, a.srv.URL, func(st contract.Stats) bool { return st.BlocksFree < st.BlocksTotal })
	cancel()
	waitMockStats(t, a.srv.URL, func(st contract.Stats) bool {
		return st.Idle() && st.Counters.RequestsAborted == 1
	})

	resp := postJSON(t, rt.URL+"/v1/completions", completionBody(t, false))
	body := mustBody(t, resp)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status %d body %s", resp.StatusCode, body)
	}
	assertRouting(t, resp, "w1", "")
	mu.Lock()
	defer mu.Unlock()
	if len(hits) != 2 || hits[0] != "w0" || hits[1] != "w1" {
		t.Fatalf("workers = %v, want [w0 w1]", hits)
	}
}

func TestConnectTimeoutBeforeAccept(t *testing.T) {
	clk := clock.NewFake(time.Unix(1_700_000_000, 0))
	var hits atomicHits
	live := startWorker(t, testWorkerConfig(), func(w *mockworker.Worker) http.Handler {
		next := w.Handler()
		return http.HandlerFunc(func(rw http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/v1/completions" {
				hits.add()
			}
			next.ServeHTTP(rw, r)
		})
	})
	live.drive()
	stuck := listenNoAccept(t)
	rt := httptest.NewServer(mustServerClock(t, configWith(t, time.Second, time.Hour, time.Hour, stuck, live.srv.URL), clk).Handler())
	t.Cleanup(rt.Close)

	got := postAsync(t, rt.URL+"/v1/completions", completionBody(t, true), http.Header{"X-Request-Id": {"client-connect"}})
	waitCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := clk.BlockUntil(waitCtx, 2); err != nil {
		t.Fatal(err)
	}
	if resp := tryResp(got); resp != nil {
		t.Fatalf("returned before the clock: %d", resp.StatusCode)
	}
	clk.Advance(time.Second - time.Millisecond)
	if resp := tryResp(got); resp != nil {
		t.Fatalf("returned %dms early: %d", 1, resp.StatusCode)
	}
	clk.Advance(time.Millisecond)
	resp := awaitResp(t, got)
	body := mustBody(t, resp)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status %d body %s", resp.StatusCode, body)
	}
	assertRouting(t, resp, "w1", "client-connect")
	if hits.n() != 1 {
		t.Fatalf("live worker saw %d requests", hits.n())
	}

	nextGot := postAsync(t, rt.URL+"/v1/completions", completionBody(t, false), http.Header{"X-Request-Id": {"client-next"}})
	if err := clk.BlockUntil(waitCtx, 2); err != nil {
		t.Fatal(err)
	}
	clk.Advance(time.Second)
	next := awaitResp(t, nextGot)
	nextBody := mustBody(t, next)
	if next.StatusCode != http.StatusOK {
		t.Fatalf("next status %d body %s", next.StatusCode, nextBody)
	}
	assertRouting(t, next, "w1", "client-next")
	if hits.n() != 2 {
		t.Fatalf("live worker saw %d requests", hits.n())
	}
}

func TestTimeToFirstByteWhenNothingIsWritten(t *testing.T) {
	cfg := testWorkerConfig()
	cfg.Hang = true
	accepted := make(chan struct{})
	lw := startWorker(t, cfg, func(w *mockworker.Worker) http.Handler {
		next := w.Handler()
		return http.HandlerFunc(func(rw http.ResponseWriter, r *http.Request) {
			_, _ = io.Copy(io.Discard, r.Body)
			select {
			case <-accepted:
			default:
				close(accepted)
			}
			next.ServeHTTP(rw, r)
		})
	})
	clk := clock.NewFake(time.Unix(1_700_000_000, 0))
	rt := httptest.NewServer(mustServerClock(t, configWith(t, time.Hour, time.Second, time.Hour, lw.srv.URL), clk).Handler())
	t.Cleanup(rt.Close)

	got := postAsync(t, rt.URL+"/v1/completions", completionBody(t, true), http.Header{"X-Request-Id": {"client-ttfb"}})
	select {
	case <-accepted:
	case resp := <-got:
		t.Fatalf("returned before accept: %d", resp.StatusCode)
	case <-time.After(5 * time.Second):
		t.Fatal("worker did not accept")
	}
	if resp := tryResp(got); resp != nil {
		t.Fatalf("returned before the clock: %d", resp.StatusCode)
	}
	waitCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := clk.BlockUntil(waitCtx, 1); err != nil {
		t.Fatal(err)
	}
	clk.Advance(time.Second - time.Millisecond)
	if resp := tryResp(got); resp != nil {
		t.Fatalf("returned early: %d", resp.StatusCode)
	}
	clk.Advance(time.Millisecond)
	resp := awaitResp(t, got)
	body := mustBody(t, resp)
	if _, err := contract.ParseHTTPError(resp.StatusCode, body, resp.Header.Get("Retry-After")); err != nil {
		t.Fatalf("status %d body %s: %v", resp.StatusCode, body, err)
	}
	assertRouting(t, resp, "w0", "client-ttfb")
	if bytes.Contains(body, []byte("upstream_failure")) {
		t.Fatalf("body %s", body)
	}
}

func TestTimeToFirstByteAfterHeaders(t *testing.T) {
	lw := startWorker(t, testWorkerConfig(), nil)
	hs := openHeldStream(t, lw, time.Hour, time.Second, time.Hour)
	hs.quiet()
	waitCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := hs.clk.BlockUntil(waitCtx, 1); err != nil {
		t.Fatal(err)
	}
	hs.clk.Advance(time.Second - time.Millisecond)
	hs.quiet()
	hs.clk.Advance(time.Millisecond)
	hs.expectUpstreamFailure()
	if hs.resp.StatusCode != http.StatusOK {
		t.Fatalf("status %d", hs.resp.StatusCode)
	}
}

func TestIdleIsBetweenEvents(t *testing.T) {
	lw := startWorker(t, testWorkerConfig(), nil)
	hs := openHeldStream(t, lw, time.Hour, time.Hour, time.Second)
	hs.quiet()
	waitCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := hs.clk.BlockUntil(waitCtx, 1); err != nil {
		t.Fatal(err)
	}
	hs.clk.Advance(time.Second)
	hs.quiet()
	lw.step()
	ev := hs.recv()
	if ev.Kind != contract.KindChunk || ev.Chunk.IsFinal() {
		t.Fatalf("first event = %+v", ev)
	}
	gapCtx, gapCancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer gapCancel()
	if err := hs.clk.BlockUntil(gapCtx, 1); err != nil {
		t.Fatal(err)
	}
	hs.clk.Advance(time.Second - time.Millisecond)
	hs.quiet()
	hs.clk.Advance(time.Millisecond)
	hs.expectUpstreamFailure()
}

func TestLongStreamIsNotCappedByTheSum(t *testing.T) {
	const gap = 4 * time.Second
	clk := clock.NewFake(time.Unix(1_700_000_000, 0))
	lw := startWorker(t, testWorkerConfig(), nil)
	rt := httptest.NewServer(mustServerClock(t, configWith(t, 2*time.Second, 5*time.Second, 5*time.Second, lw.srv.URL), clk).Handler())
	t.Cleanup(rt.Close)
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	resp := postWhenReady(t, ctx, rt.URL+"/v1/completions", completionN(t, true, 4))
	defer resp.Body.Close()
	assertRouting(t, resp, "w0", "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status %d", resp.StatusCode)
	}
	events, errs := readEvents(ctx, resp.Body)
	hs := &heldStream{t: t, lw: lw, clk: clk, resp: resp, events: events, errs: errs}
	for i := range 4 {
		waitCtx, waitCancel := context.WithTimeout(context.Background(), 5*time.Second)
		if err := clk.BlockUntil(waitCtx, 1); err != nil {
			waitCancel()
			t.Fatal(err)
		}
		waitCancel()
		clk.Advance(gap)
		lw.step()
		ev := hs.recv()
		if ev.Kind != contract.KindChunk || ev.Chunk.IsFinal() != (i == 3) {
			t.Fatalf("event %d = %+v", i, ev)
		}
	}
	ev := hs.recv()
	if ev.Kind != contract.KindDone {
		t.Fatalf("after the final chunk = %+v, want [DONE]", ev)
	}
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status changed to %d", resp.StatusCode)
	}
}

func TestRequestIDEchoAndGenerated(t *testing.T) {
	var mu sync.Mutex
	var seen []string
	lw := startWorker(t, testWorkerConfig(), func(w *mockworker.Worker) http.Handler {
		next := w.Handler()
		return http.HandlerFunc(func(rw http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/v1/completions" {
				mu.Lock()
				seen = append(seen, r.Header.Get("X-Request-Id"))
				mu.Unlock()
			}
			next.ServeHTTP(rw, r)
		})
	})
	lw.drive()
	rt := httptest.NewServer(mustServer(t, configFor(t, lw.srv.URL)).Handler())
	t.Cleanup(rt.Close)

	echo := postJSONHeader(t, rt.URL+"/v1/completions", completionBody(t, false), http.Header{"X-Request-Id": {"client-7"}})
	echoBody := mustBody(t, echo)
	if echo.StatusCode != http.StatusOK {
		t.Fatalf("status %d body %s", echo.StatusCode, echoBody)
	}
	assertRouting(t, echo, "w0", "client-7")

	generated := postJSON(t, rt.URL+"/v1/completions", completionBody(t, false))
	genBody := mustBody(t, generated)
	if generated.StatusCode != http.StatusOK {
		t.Fatalf("status %d body %s", generated.StatusCode, genBody)
	}
	assertRouting(t, generated, "w0", "")
	genID := generated.Header.Get("X-Request-Id")
	if genID == "client-7" {
		t.Fatal("generated id reused the client id")
	}
	mu.Lock()
	defer mu.Unlock()
	if len(seen) != 2 || seen[0] != "client-7" || seen[1] != genID {
		t.Fatalf("worker saw %q, want [%q %q]", seen, "client-7", genID)
	}
}

type atomicHits struct {
	mu sync.Mutex
	v  int
}

func (h *atomicHits) add() {
	h.mu.Lock()
	h.v++
	h.mu.Unlock()
}

func (h *atomicHits) n() int {
	h.mu.Lock()
	defer h.mu.Unlock()
	return h.v
}

type heldStream struct {
	t      *testing.T
	lw     *liveWorker
	clk    *clock.Fake
	resp   *http.Response
	events <-chan contract.Event
	errs   <-chan error
	cancel context.CancelFunc
}

func openHeldStream(t *testing.T, lw *liveWorker, connect, ttfb, idle time.Duration) *heldStream {
	t.Helper()
	clk := clock.NewFake(time.Unix(1_700_000_000, 0))
	rt := httptest.NewServer(mustServerClock(t, configWith(t, connect, ttfb, idle, lw.srv.URL), clk).Handler())
	t.Cleanup(rt.Close)
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	resp := postWhenReady(t, ctx, rt.URL+"/v1/completions", completionBody(t, true))
	t.Cleanup(func() { resp.Body.Close() })
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(resp.Body)
		t.Fatalf("status %d body %s", resp.StatusCode, b)
	}
	assertRouting(t, resp, "w0", "")
	events, errs := readEvents(ctx, resp.Body)
	return &heldStream{t: t, lw: lw, clk: clk, resp: resp, events: events, errs: errs, cancel: cancel}
}

func (h *heldStream) quiet() {
	h.t.Helper()
	select {
	case ev := <-h.events:
		h.t.Fatalf("event arrived before the clock advanced: %+v", ev)
	case err := <-h.errs:
		h.t.Fatalf("stream ended: %v", err)
	default:
	}
}

func (h *heldStream) recv() contract.Event {
	h.t.Helper()
	select {
	case ev := <-h.events:
		if ev.Kind == contract.KindError {
			h.t.Fatalf("mid-stream error: %+v", ev.Error)
		}
		return ev
	case err := <-h.errs:
		h.t.Fatal(err)
	case <-time.After(5 * time.Second):
		h.t.Fatal("timed out waiting for an event")
	}
	return contract.Event{}
}

func (h *heldStream) expectUpstreamFailure() {
	h.t.Helper()
	select {
	case ev := <-h.events:
		if ev.Kind != contract.KindError || ev.Error.Type != TypeUpstreamFailure {
			h.t.Fatalf("event after the gap: %+v", ev)
		}
	case err := <-h.errs:
		h.t.Fatalf("stream ended without an error event: %v", err)
	case <-time.After(5 * time.Second):
		h.t.Fatal("stream did not end")
	}
	select {
	case ev := <-h.events:
		h.t.Fatalf("event after upstream_failure: %+v", ev)
	case <-h.errs:
	case <-time.After(5 * time.Second):
		h.t.Fatal("stream did not close after upstream_failure")
	}
}

func mustServerClock(t *testing.T, cfg Config, clk clock.Clock) *Server {
	t.Helper()
	s, err := newWithClock(cfg, clk)
	if err != nil {
		t.Fatal(err)
	}
	s.obs.log = io.Discard
	return s
}

func assertRouting(t *testing.T, resp *http.Response, workerID, requestID string) {
	t.Helper()
	if got := resp.Header.Get("X-Routed-To"); got != workerID {
		t.Fatalf("X-Routed-To = %q, want %q", got, workerID)
	}
	if got := resp.Header.Get("X-Routing-Reason"); got != PolicyRoundRobin {
		t.Fatalf("X-Routing-Reason = %q", got)
	}
	gotID := resp.Header.Get("X-Request-Id")
	if gotID == "" {
		t.Fatal("X-Request-Id empty")
	}
	if requestID != "" && gotID != requestID {
		t.Fatalf("X-Request-Id = %q, want %q", gotID, requestID)
	}
}

func waitMockStats(t *testing.T, base string, ok func(contract.Stats) bool) contract.Stats {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	var last contract.Stats
	for {
		resp, err := http.Get(base + "/stats")
		if err != nil {
			t.Fatal(err)
		}
		body, err := io.ReadAll(resp.Body)
		resp.Body.Close()
		if err != nil {
			t.Fatal(err)
		}
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("/stats = %d %s", resp.StatusCode, body)
		}
		last, err = contract.ParseStats(body)
		if err != nil {
			t.Fatalf("/stats: %v body %s", err, body)
		}
		if ok(last) {
			return last
		}
		if time.Now().After(deadline) {
			t.Fatalf("stats never matched: blocks_free=%d blocks_total=%d running=%d waiting=%d aborted=%d",
				last.BlocksFree, last.BlocksTotal, last.RequestsRunning, last.RequestsWaiting, last.Counters.RequestsAborted)
		}
		runtime.Gosched()
	}
}

func postAsync(t *testing.T, url, body string, hdr http.Header) <-chan *http.Response {
	t.Helper()
	got := make(chan *http.Response, 1)
	go func() {
		resp, err := post(url, body, hdr)
		if err != nil {
			t.Errorf("post: %v", err)
			return
		}
		got <- resp
	}()
	return got
}

func postJSONHeader(t *testing.T, url, body string, hdr http.Header) *http.Response {
	t.Helper()
	resp, err := post(url, body, hdr)
	if err != nil {
		t.Fatal(err)
	}
	return resp
}

func post(url, body string, hdr http.Header) (*http.Response, error) {
	req, err := http.NewRequest(http.MethodPost, url, strings.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	for k, vs := range hdr {
		for _, v := range vs {
			req.Header.Add(k, v)
		}
	}
	return http.DefaultClient.Do(req)
}

func tryResp(got <-chan *http.Response) *http.Response {
	select {
	case resp := <-got:
		return resp
	default:
		return nil
	}
}

func awaitResp(t *testing.T, got <-chan *http.Response) *http.Response {
	t.Helper()
	select {
	case resp := <-got:
		if resp == nil {
			t.Fatal("missing response")
		}
		return resp
	case <-time.After(5 * time.Second):
		t.Fatal("response did not arrive after the clock advanced")
	}
	return nil
}

func completionN(t *testing.T, stream bool, n int) string {
	t.Helper()
	b, err := json.Marshal(map[string]any{
		"model": "mock", "prompt": "hi", "max_tokens": n, "stream": stream,
	})
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func listenNoAccept(t *testing.T) string {
	t.Helper()
	fd, err := syscall.Socket(syscall.AF_INET, syscall.SOCK_STREAM, 0)
	if err != nil {
		t.Fatal(err)
	}
	fail := func(err error) {
		t.Helper()
		syscall.Close(fd)
		t.Fatal(err)
	}
	if err := syscall.SetsockoptInt(fd, syscall.SOL_SOCKET, syscall.SO_REUSEADDR, 1); err != nil {
		fail(err)
	}
	if err := syscall.Bind(fd, &syscall.SockaddrInet4{Addr: [4]byte{127, 0, 0, 1}}); err != nil {
		fail(err)
	}
	if err := syscall.Listen(fd, 1); err != nil {
		fail(err)
	}
	sa, err := syscall.Getsockname(fd)
	if err != nil {
		fail(err)
	}
	f := os.NewFile(uintptr(fd), "listen")
	ln, err := net.FileListener(f)
	if err != nil {
		f.Close()
		t.Fatal(err)
	}
	addr := fmt.Sprintf("127.0.0.1:%d", sa.(*syscall.SockaddrInet4).Port)
	held, err := net.Dial("tcp", addr)
	if err != nil {
		ln.Close()
		f.Close()
		t.Fatal(err)
	}
	t.Cleanup(func() {
		held.Close()
		ln.Close()
		f.Close()
	})
	return "http://" + addr
}
