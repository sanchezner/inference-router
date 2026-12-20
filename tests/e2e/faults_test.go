package e2e_test

import (
	"context"
	"io"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/sanchezner/inference-router/internal/clock"
	"github.com/sanchezner/inference-router/internal/contract"
	"github.com/sanchezner/inference-router/internal/router"
)

func TestWorkerDiesMidStream(t *testing.T) {
	dyingCfg := mockConfig()
	dyingCfg.DieAfter = 1
	dying := startMock(t, dyingCfg, nil)
	dying.drive()
	live := startMock(t, mockConfig(), nil)
	live.drive()
	rt := startRouter(t, routerConfig(t, time.Second, 5*time.Second, 30*time.Second, 0, dying.srv.URL, live.srv.URL), nil)

	resp := postJSON(t, rt.URL+"/v1/completions", completionBody(t, true))
	body := mustBody(t, resp)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status %d body %s", resp.StatusCode, body)
	}
	assertRouted(t, resp, "w0")
	evs := parseEvents(t, body)
	if len(evs) < 2 {
		t.Fatalf("events = %+v body %s", evs, body)
	}
	last := evs[len(evs)-1]
	if last.Kind != contract.KindError || last.Error.Type != router.TypeUpstreamFailure {
		t.Fatalf("last event = %+v body %s", last, body)
	}
	for _, ev := range evs {
		if ev.Kind == contract.KindDone {
			t.Fatalf("dead worker finished cleanly: %+v", evs)
		}
	}

	health, err := rt.Client().Get(rt.URL + "/health")
	if err != nil {
		t.Fatal(err)
	}
	health.Body.Close()
	if health.StatusCode != http.StatusOK {
		t.Fatalf("router health after mid-stream death = %d", health.StatusCode)
	}

	next := postJSON(t, rt.URL+"/v1/completions", completionBody(t, true))
	nextBody := mustBody(t, next)
	if next.StatusCode != http.StatusOK {
		t.Fatalf("next status %d body %s", next.StatusCode, nextBody)
	}
	assertRouted(t, next, "w1")
	nextEvs := parseEvents(t, nextBody)
	if len(nextEvs) == 0 || nextEvs[len(nextEvs)-1].Kind != contract.KindDone {
		t.Fatalf("next events = %+v body %s", nextEvs, nextBody)
	}
}

func TestWorkerDownRetriesElsewhere(t *testing.T) {
	down := startMock(t, mockConfig(), nil)
	down.kill()
	live := startMock(t, mockConfig(), nil)
	live.drive()
	rt := startRouter(t, routerConfig(t, time.Second, 5*time.Second, 30*time.Second, 0, down.srv.URL, live.srv.URL), nil)

	resp := postJSON(t, rt.URL+"/v1/completions", completionBody(t, true))
	body := mustBody(t, resp)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status %d body %s", resp.StatusCode, body)
	}
	assertRouted(t, resp, "w1")
	evs := parseEvents(t, body)
	if len(evs) != 4 || evs[3].Kind != contract.KindDone {
		t.Fatalf("events = %+v", evs)
	}
	for _, ev := range evs {
		if ev.Kind == contract.KindError {
			t.Fatalf("client saw the failed attempt: %+v", ev)
		}
	}
}

func TestHangTimesOutThenRetries(t *testing.T) {
	hangCfg := mockConfig()
	hangCfg.Hang = true
	stuck := startMock(t, hangCfg, nil)
	live := startMock(t, mockConfig(), nil)
	live.drive()

	clk := clock.NewFake(time.Unix(1_700_000_000, 0))
	rt := startRouter(t, routerConfig(t, time.Hour, time.Second, time.Hour, 0, stuck.srv.URL, live.srv.URL), clk)

	got := postAsync(t, rt.URL+"/v1/completions", completionBody(t, true))
	waitCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := clk.BlockUntil(waitCtx, 1); err != nil {
		t.Fatal(err)
	}
	clk.Advance(time.Second)
	var resp *http.Response
	select {
	case resp = <-got:
	case <-time.After(5 * time.Second):
		t.Fatal("retry did not finish")
	}
	body := mustBody(t, resp)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status %d body %s", resp.StatusCode, body)
	}
	assertRouted(t, resp, "w1")
	evs := parseEvents(t, body)
	if len(evs) != 4 || evs[3].Kind != contract.KindDone {
		t.Fatalf("events = %+v", evs)
	}
}

func TestClientDisconnectReturnsCapacity(t *testing.T) {
	worker := startMock(t, mockConfig(), nil)
	rt := startRouter(t, routerConfig(t, time.Hour, time.Hour, time.Hour, 0, worker.srv.URL), nil)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, rt.URL+"/v1/completions", strings.NewReader(completionBody(t, true)))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Content-Type", "application/json")
	got := make(chan *http.Response, 1)
	errc := make(chan error, 1)
	go func() {
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			errc <- err
			return
		}
		got <- resp
	}()

	var resp *http.Response
	select {
	case resp = <-got:
	case err := <-errc:
		t.Fatal(err)
	case <-time.After(5 * time.Second):
		t.Fatal("headers did not arrive")
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(resp.Body)
		t.Fatalf("status %d body %s", resp.StatusCode, b)
	}

	before := waitStats(t, worker.srv.URL, func(st contract.Stats) bool {
		return st.BlocksFree < st.BlocksTotal
	})
	cancel()
	after := waitStats(t, worker.srv.URL, func(st contract.Stats) bool {
		return st.Idle() && st.Counters.RequestsAborted > before.Counters.RequestsAborted
	})
	if after.BlocksFree != after.BlocksTotal || after.RequestsRunning != 0 || after.RequestsWaiting != 0 {
		t.Fatalf("after cancel: %+v", after)
	}
}

func TestAllWorkersDownReturnsUnavailable(t *testing.T) {
	a := startMock(t, mockConfig(), nil)
	b := startMock(t, mockConfig(), nil)
	a.kill()
	b.kill()
	rt := startRouter(t, routerConfig(t, time.Second, 5*time.Second, 30*time.Second, 0, a.srv.URL, b.srv.URL), nil)

	resp := postJSON(t, rt.URL+"/v1/completions", completionBody(t, false))
	body := mustBody(t, resp)
	if _, err := contract.ParseHTTPError(resp.StatusCode, body, resp.Header.Get("Retry-After")); err != nil {
		t.Fatalf("status %d body %s: %v", resp.StatusCode, body, err)
	}
	if resp.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("status %d", resp.StatusCode)
	}
}
