package contract_test

import (
	"bufio"
	"context"
	"encoding/json"
	"io"
	"math"
	"net/http"
	"os"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/sanchezner/inference-router/internal/clock"
	"github.com/sanchezner/inference-router/internal/contract"
)

// worker checklist kinda
func TestConformance(t *testing.T) {
	paced := openPaced(t)
	checks := []struct {
		name string
		fn   func(*testing.T, *client)
	}{
		{"health", checkHealth},
		{"stats", checkStats},
		{"sse_order", checkSSE},
		{"usage_cached_tokens", checkUsage},
		{"impossible_413", checkImpossible},
	}
	for _, tc := range checks {
		t.Run(tc.name, func(t *testing.T) {
			tc.fn(t, paced)
		})
	}

	t.Run("queue_full_429", func(t *testing.T) { checkQueueFull(t, openStill(t, paced)) })
	t.Run("cancel_returns_blocks", func(t *testing.T) { checkCancel(t, openStill(t, paced)) })
}

func checkHealth(t *testing.T, c *client) {
	assertHealth(t, c, contract.HealthOK)
}

func checkStats(t *testing.T, c *client) {
	st := c.stats(t)
	if st.ContractVersion != contract.Version {
		t.Fatalf("contract_version %q, this suite speaks %q", st.ContractVersion, contract.Version)
	}
	if !st.Idle() {
		t.Fatalf("blocks_free=%d blocks_total=%d running=%d waiting=%d pending_prefill=%d",
			st.BlocksFree, st.BlocksTotal, st.RequestsRunning, st.RequestsWaiting, st.PendingPrefillTokens)
	}
}

func checkSSE(t *testing.T, c *client) {
	st := c.waitIdle(t)
	const maxTokens = 4
	ctx, cancel := context.WithTimeout(context.Background(), requestTimeout)
	defer cancel()
	resp := c.post(t, ctx, mustJSON(t, map[string]any{
		"model":      st.ModelID,
		"prompt":     "hello",
		"max_tokens": maxTokens,
		"stream":     true,
	}))
	chunks := readSSE(t, ctx, resp)
	assertStream(t, chunks, st.ModelID, maxTokens)
	after := c.waitIdle(t)
	assertMonotonic(t, st.Counters, after.Counters)
	if after.Counters.RequestsFinished < st.Counters.RequestsFinished+1 {
		t.Fatalf("requests_finished did not move: %+v then %+v", st.Counters, after.Counters)
	}
}

func checkUsage(t *testing.T, c *client) {
	st := c.waitIdle(t)
	prompt := strings.Repeat("ab", 128)
	first := c.complete(t, st.ModelID, prompt, true)
	second := c.complete(t, st.ModelID, prompt, false)
	if second.Usage.PromptTokens != first.Usage.PromptTokens {
		t.Fatalf("prompt_tokens %d then %d", first.Usage.PromptTokens, second.Usage.PromptTokens)
	}
	if second.Usage.PromptTokensDetails.CachedTokens < first.Usage.PromptTokensDetails.CachedTokens {
		t.Fatalf("cached_tokens went backwards: %d then %d",
			first.Usage.PromptTokensDetails.CachedTokens, second.Usage.PromptTokensDetails.CachedTokens)
	}
	if !c.live && second.Usage.PromptTokensDetails.CachedTokens == 0 {
		t.Fatal("mock reported cached_tokens 0 for a prompt it had just served")
	}
	after := c.waitIdle(t)
	assertMonotonic(t, st.Counters, after.Counters)
}

func checkImpossible(t *testing.T, c *client) {
	st := c.waitIdle(t)
	pool := poolTokens(t, st)
	if pool >= math.MaxInt {
		t.Fatal("pool too large to construct an impossible request")
	}
	ctx, cancel := context.WithTimeout(context.Background(), requestTimeout)
	defer cancel()
	resp := c.post(t, ctx, mustJSON(t, map[string]any{
		"model":      st.ModelID,
		"prompt":     "x",
		"max_tokens": pool + 1,
		"stream":     false,
	}))
	expectHTTPError(t, resp, http.StatusRequestEntityTooLarge)
	after := c.stats(t)
	assertMonotonic(t, st.Counters, after.Counters)
	if after.Counters.RequestsRejected < st.Counters.RequestsRejected+1 {
		t.Fatalf("requests_rejected did not move: %+v then %+v", st.Counters, after.Counters)
	}
	if after.BlocksFree != st.BlocksFree || !after.Idle() {
		t.Fatalf("413 changed the pool: %+v", after)
	}
}

func checkQueueFull(t *testing.T, c *client) {
	before := c.waitIdle(t)
	body := holdBody(t, before)
	out := holdMany(t, c, body, fillLimit(t))
	defer release(out)

	accepted := 0
	rejected := 0
	for i := range out {
		a := &out[i]
		if a.resp == nil {
			t.Fatal("missing response")
		}
		switch a.resp.StatusCode {
		case http.StatusOK:
			accepted++
		case http.StatusTooManyRequests:
			expectHTTPError(t, a.resp, http.StatusTooManyRequests)
			a.resp = nil
			if a.cancel != nil {
				a.cancel()
				a.cancel = nil
			}
			rejected++
		case http.StatusRequestEntityTooLarge:
			b := drain(t, a.resp)
			a.resp = nil
			t.Fatalf("hold request does not fit in the pool: %s", b)
		default:
			code := a.resp.StatusCode
			b := drain(t, a.resp)
			a.resp = nil
			t.Fatalf("status %d body %s", code, b)
		}
	}
	if accepted == 0 {
		t.Fatal("queue filled before any request was accepted")
	}
	if rejected == 0 {
		t.Fatalf("no 429 after %d in-flight requests; the queue must reject before that (set CONFORMANCE_FILL to raise the cap)", len(out))
	}

	mid := c.waitStats(t, func(st contract.Stats) bool {
		return !st.Idle() && st.BlocksFree < st.BlocksTotal
	}, "held requests never reserved blocks")
	assertMonotonic(t, before.Counters, mid.Counters)
	if mid.Counters.RequestsRejected < before.Counters.RequestsRejected+rejected {
		t.Fatalf("requests_rejected %d, want at least %d more than %d",
			mid.Counters.RequestsRejected, rejected, before.Counters.RequestsRejected)
	}

	release(out)
	after := c.waitStats(t, func(st contract.Stats) bool {
		return st.BlocksFree == st.BlocksTotal && st.Idle()
	}, "cancellation did not return blocks_free to blocks_total")
	assertMonotonic(t, mid.Counters, after.Counters)
	assertAccounted(t, before.Counters, after.Counters, accepted)
}

func checkCancel(t *testing.T, c *client) {
	before := c.waitIdle(t)
	body := holdBody(t, before)
	var held []arrival
	defer func() { release(held) }()
	for range 8 {
		resp, cancel, err := c.postHold(body)
		if err != nil {
			t.Fatal(err)
		}
		if resp.StatusCode == http.StatusTooManyRequests {
			expectHTTPError(t, resp, http.StatusTooManyRequests)
			cancel()
			break
		}
		if resp.StatusCode != http.StatusOK {
			b := drain(t, resp)
			cancel()
			t.Fatalf("status %d body %s", resp.StatusCode, b)
		}
		held = append(held, arrival{resp: resp, cancel: cancel})
	}
	if len(held) == 0 {
		t.Fatal("no request accepted")
	}
	_ = c.waitStats(t, func(st contract.Stats) bool {
		return st.BlocksFree < st.BlocksTotal
	}, "accepted request reserved no blocks")

	n := len(held)
	release(held)
	after := c.waitStats(t, func(st contract.Stats) bool {
		return st.BlocksFree == st.BlocksTotal && st.Idle()
	}, "cancellation did not return blocks_free to blocks_total")
	assertMonotonic(t, before.Counters, after.Counters)
	assertAccounted(t, before.Counters, after.Counters, n)
}

func TestHealthStates(t *testing.T) {
	cfg := conformanceConfig()
	cfg.StartupDelay = time.Hour
	clk := clock.NewFake(epoch)
	rig := boot(t, cfg, clk, false)

	steps := []struct {
		name   string
		status string
		act    func(t *testing.T)
	}{
		{"starting", contract.HealthStarting, func(*testing.T) {}},
		{"ok", contract.HealthOK, func(t *testing.T) { rig.clk.Advance(time.Hour) }},
		{"draining", contract.HealthDraining, func(t *testing.T) {
			if err := rig.w.Drain(context.Background()); err != nil {
				t.Fatal(err)
			}
		}},
	}
	for _, step := range steps {
		t.Run(step.name, func(t *testing.T) {
			step.act(t)
			assertHealth(t, rig.client, step.status)
			if step.status != contract.HealthOK {
				st := rig.client.stats(t)
				assertRefuses(t, rig.client, st.ModelID)
			}
		})
	}
}

func assertHealth(t *testing.T, c *client, status string) {
	t.Helper()
	want := contract.Health{Status: status}
	if err := want.Validate(); err != nil {
		t.Fatal(err)
	}
	code, hdr, body := c.get(t, "/health")
	if got := mediaType(t, hdr); got != "application/json" {
		t.Fatalf("/health Content-Type %s", got)
	}
	h, err := contract.ParseHealth(body)
	if err != nil {
		t.Fatalf("/health %s: %v", body, err)
	}
	if h.Status != status || code != want.StatusCode() {
		t.Fatalf("/health = %d %q, want %d %q", code, h.Status, want.StatusCode(), status)
	}
}

func assertRefuses(t *testing.T, c *client, model string) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), requestTimeout)
	defer cancel()
	resp := c.post(t, ctx, mustJSON(t, map[string]any{
		"model": model, "prompt": "hi", "max_tokens": 1, "stream": true,
	}))
	expectHTTPError(t, resp, http.StatusServiceUnavailable)
}

func (c *client) complete(t *testing.T, model, prompt string, extra bool) contract.Chunk {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), requestTimeout)
	defer cancel()
	payload := map[string]any{
		"model": model, "prompt": prompt, "max_tokens": 1, "stream": false,
	}
	if extra {
		payload["metadata"] = map[string]any{"ignored": true}
	}
	resp := c.post(t, ctx, mustJSON(t, payload))
	if resp.StatusCode != http.StatusOK {
		b := drain(t, resp)
		t.Fatalf("completion %d %s", resp.StatusCode, b)
	}
	if got := mediaType(t, resp.Header); got != "application/json" {
		t.Fatalf("Content-Type %s", got)
	}
	b := drain(t, resp)
	ch, err := contract.ParseFinalChunk(b)
	if err != nil {
		t.Fatalf("body %s: %v", b, err)
	}
	if ch.Model != model {
		t.Fatalf("model %q, want %q", ch.Model, model)
	}
	assertFinal(t, ch, 1, -1)
	return ch
}

func readSSE(t *testing.T, ctx context.Context, resp *http.Response) []contract.Chunk {
	t.Helper()
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		t.Fatalf("stream %d %s", resp.StatusCode, b)
	}
	if got := mediaType(t, resp.Header); got != "text/event-stream" {
		t.Fatalf("Content-Type %s, want text/event-stream", got)
	}
	r := bufio.NewReader(resp.Body)
	var chunks []contract.Chunk
	sawFinal := false
	for {
		ev, err := contract.ReadEvent(ctx, r)
		if err != nil {
			t.Fatalf("after %d chunks: %v", len(chunks), err)
		}
		switch ev.Kind {
		case contract.KindError:
			t.Fatalf("error event %s: %s", ev.Error.Type, ev.Error.Message)
		case contract.KindDone:
			if !sawFinal {
				t.Fatal("[DONE] before the final chunk")
			}
			if _, err := contract.ReadEvent(ctx, r); err != io.EOF {
				t.Fatalf("after [DONE]: %v, want EOF", err)
			}
			return chunks
		case contract.KindChunk:
			if sawFinal {
				t.Fatal("chunk after the final chunk")
			}
			if ev.Chunk.IsFinal() {
				sawFinal = true
			}
			chunks = append(chunks, ev.Chunk)
		default:
			t.Fatalf("event kind %q", ev.Kind)
		}
	}
}

func assertStream(t *testing.T, chunks []contract.Chunk, model string, maxTokens int) {
	t.Helper()
	if len(chunks) == 0 {
		t.Fatal("stream had no chunks")
	}
	last := chunks[len(chunks)-1]
	if !last.IsFinal() {
		t.Fatal("last chunk is not final")
	}
	id := chunks[0].ID
	if id == "" {
		t.Fatal("empty id")
	}
	for i, ch := range chunks {
		if ch.ID != id {
			t.Fatalf("chunk %d id %q, want %q", i, ch.ID, id)
		}
		if ch.Model != model {
			t.Fatalf("chunk %d model %q, want %q", i, ch.Model, model)
		}
		if i < len(chunks)-1 && ch.IsFinal() {
			t.Fatalf("chunk %d finished before the last event", i)
		}
	}
	assertFinal(t, last, maxTokens, len(chunks))
}

func assertFinal(t *testing.T, ch contract.Chunk, maxTokens, chunks int) {
	t.Helper()
	if !ch.IsFinal() {
		t.Fatal("chunk is not final")
	}
	if ch.Usage == nil {
		t.Fatal("final chunk has no usage")
	}
	u := *ch.Usage
	if u.PromptTokens < 1 {
		t.Fatalf("prompt_tokens %d", u.PromptTokens)
	}
	if u.CompletionTokens < 1 || u.CompletionTokens > maxTokens {
		t.Fatalf("completion_tokens %d, max_tokens %d", u.CompletionTokens, maxTokens)
	}
	if chunks >= 0 && u.CompletionTokens != chunks {
		t.Fatalf("completion_tokens %d, chunk events %d", u.CompletionTokens, chunks)
	}
	cached := u.PromptTokensDetails.CachedTokens
	if cached < 0 || cached > u.PromptTokens {
		t.Fatalf("cached_tokens %d, prompt_tokens %d", cached, u.PromptTokens)
	}
	if ch.FinishReason == contract.FinishLength && u.CompletionTokens != maxTokens {
		t.Fatalf("finish_reason length but completion_tokens %d != max_tokens %d", u.CompletionTokens, maxTokens)
	}
}

func holdMany(t *testing.T, c *client, body string, n int) []arrival {
	t.Helper()
	out := make([]arrival, n)
	errc := make(chan error, n)
	var wg sync.WaitGroup
	for i := range n {
		wg.Add(1)
		go func() {
			defer wg.Done()
			resp, cancel, err := c.postHold(body)
			if err != nil {
				errc <- err
				return
			}
			out[i] = arrival{resp: resp, cancel: cancel}
		}()
	}
	wg.Wait()
	close(errc)
	for err := range errc {
		release(out)
		t.Fatal(err)
	}
	return out
}

func holdBody(t *testing.T, st contract.Stats) string {
	t.Helper()
	n := poolTokens(t, st) - st.BlockSize
	if n > 4096 {
		n = 4096
	}
	if n < 1 {
		n = 1
	}
	return mustJSON(t, map[string]any{
		"model": st.ModelID, "prompt": "hi", "max_tokens": n, "stream": true,
	})
}

func poolTokens(t *testing.T, st contract.Stats) int {
	t.Helper()
	if st.BlockSize < 1 || st.BlocksTotal < 1 {
		t.Fatalf("empty pool: %+v", st)
	}
	pool := st.BlocksTotal * st.BlockSize
	if pool/st.BlockSize != st.BlocksTotal {
		t.Fatalf("blocks_total %d * block_size %d overflows", st.BlocksTotal, st.BlockSize)
	}
	return pool
}

func fillLimit(t *testing.T) int {
	t.Helper()
	v := os.Getenv("CONFORMANCE_FILL")
	if v == "" {
		return 32
	}
	n, err := strconv.Atoi(v)
	if err != nil || n < 1 {
		t.Fatalf("CONFORMANCE_FILL=%q", v)
	}
	return n
}

func mustJSON(t *testing.T, v any) string {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func expectHTTPError(t *testing.T, resp *http.Response, status int) contract.HTTPError {
	t.Helper()
	b := drain(t, resp)
	if resp.StatusCode != status {
		t.Fatalf("status %d body %s, want %d", resp.StatusCode, b, status)
	}
	if got := mediaType(t, resp.Header); got != "application/json" {
		t.Fatalf("Content-Type %s, want application/json", got)
	}
	e, err := contract.ParseHTTPError(resp.StatusCode, b, resp.Header.Get("Retry-After"))
	if err != nil {
		t.Fatalf("error response: %v body %s", err, b)
	}
	return e
}

func drain(t *testing.T, resp *http.Response) []byte {
	t.Helper()
	defer resp.Body.Close()
	b, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func assertMonotonic(t *testing.T, before, after contract.Counters) {
	t.Helper()
	if after.RequestsFinished < before.RequestsFinished ||
		after.RequestsAborted < before.RequestsAborted ||
		after.RequestsRejected < before.RequestsRejected ||
		after.TokensGenerated < before.TokensGenerated ||
		after.PrefixCacheHitTokens < before.PrefixCacheHitTokens ||
		after.PrefixCacheQueryTokens < before.PrefixCacheQueryTokens {
		t.Fatalf("counters went backwards: %+v then %+v", before, after)
	}
}

func assertAccounted(t *testing.T, before, after contract.Counters, n int) {
	t.Helper()
	got := (after.RequestsFinished - before.RequestsFinished) + (after.RequestsAborted - before.RequestsAborted)
	if got < n {
		t.Fatalf("accepted %d requests, finished+aborted rose by %d (%+v -> %+v)", n, got, before, after)
	}
}
