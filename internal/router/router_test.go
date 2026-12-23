package router

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestAdminWorkersFromConfigFile(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "router.json")
	body := []byte(`{
		"workers": [
			{"id": "a", "url": "http://127.0.0.1:8001"},
			{"id": "b", "url": "http://127.0.0.1:8002/"}
		],
		"timeouts": {"connect": "1s", "time_to_first_byte": "5s", "idle": "30s"},
		"health": {"interval": "1h", "failures_to_eject": 3, "successes_to_reinstate": 2, "backoff": "5s"},
		"policy": "roundrobin"
	}`)
	if err := os.WriteFile(path, body, 0o644); err != nil {
		t.Fatal(err)
	}
	cfg, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Policy != PolicyRoundRobin {
		t.Fatalf("policy = %q", cfg.Policy)
	}
	wantTimeouts := Timeouts{
		Connect:         time.Second,
		TimeToFirstByte: 5 * time.Second,
		Idle:            30 * time.Second,
	}
	if cfg.Timeouts != wantTimeouts {
		t.Fatalf("timeouts = %+v", cfg.Timeouts)
	}
	if cfg.Shutdown != 5*time.Second {
		t.Fatalf("shutdown default = %s", cfg.Shutdown)
	}

	srv := httptest.NewServer(mustServer(t, cfg).Handler())
	t.Cleanup(srv.Close)

	resp, err := srv.Client().Get(srv.URL + "/admin/workers")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d", resp.StatusCode)
	}
	if ct := resp.Header.Get("Content-Type"); ct != "application/json" {
		t.Fatalf("content-type = %q", ct)
	}
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	root := decodeObject(t, raw)
	if _, ok := root["workers"]; !ok || len(root) != 1 {
		t.Fatalf("admin keys = %s", raw)
	}
	var listed []map[string]json.RawMessage
	if err := json.Unmarshal(root["workers"], &listed); err != nil {
		t.Fatal(err)
	}
	want := []Worker{{ID: "a", URL: "http://127.0.0.1:8001"}, {ID: "b", URL: "http://127.0.0.1:8002/"}}
	if len(listed) != len(want) {
		t.Fatalf("workers = %s", raw)
	}
	for i, wk := range want {
		if len(listed[i]) != 3 {
			t.Fatalf("worker %d keys = %s", i, listed[i])
		}
		if jsonString(t, listed[i]["id"]) != wk.ID || jsonString(t, listed[i]["url"]) != wk.URL {
			t.Fatalf("worker %d = %s", i, listed[i])
		}
		if jsonString(t, listed[i]["state"]) != StateHealthy {
			t.Fatalf("worker %d state = %s", i, listed[i]["state"])
		}
	}
}

func TestHealthIsProcessUp(t *testing.T) {
	srv := httptest.NewServer(mustServer(t, handConfig()).Handler())
	t.Cleanup(srv.Close)

	resp, err := srv.Client().Get(srv.URL + "/health")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d", resp.StatusCode)
	}
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	root := decodeObject(t, raw)
	if len(root) != 1 || jsonString(t, root["status"]) != "ok" {
		t.Fatalf("health = %s", raw)
	}
}

func TestMethodsStayNarrow(t *testing.T) {
	srv := httptest.NewServer(mustServer(t, handConfig()).Handler())
	t.Cleanup(srv.Close)
	status := func(method, path string) int {
		t.Helper()
		req, err := http.NewRequest(method, srv.URL+path, nil)
		if err != nil {
			t.Fatal(err)
		}
		resp, err := srv.Client().Do(req)
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		return resp.StatusCode
	}
	if status(http.MethodGet, "/v1/completions") != http.StatusMethodNotAllowed {
		t.Fatal("completions accepted GET")
	}
	if status(http.MethodPost, "/admin/workers") != http.StatusMethodNotAllowed {
		t.Fatal("admin workers accepted POST")
	}
	if status(http.MethodGet, "/admin/workers/a/drain") != http.StatusMethodNotAllowed {
		t.Fatal("drain accepted GET")
	}
	if status(http.MethodPost, "/health") != http.StatusMethodNotAllowed {
		t.Fatal("health accepted POST")
	}
	if status(http.MethodPost, "/metrics") != http.StatusMethodNotAllowed {
		t.Fatal("metrics accepted POST")
	}
}

func TestLoadMissingFile(t *testing.T) {
	_, err := Load(filepath.Join(t.TempDir(), "missing.json"))
	if !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("err = %v", err)
	}
}

func TestParseRejects(t *testing.T) {
	cases := []struct {
		name string
		body string
		want string
	}{
		{"no workers", doc(`"workers":[]`, validTimeouts, validHealth, validPolicy), "at least one"},
		{"duplicate id", doc(`"workers":[{"id":"a","url":"http://127.0.0.1:8001"},{"id":"a","url":"http://127.0.0.1:8002"}]`, validTimeouts, validHealth, validPolicy), "duplicates"},
		{"blank id", doc(`"workers":[{"id":" ","url":"http://127.0.0.1:8001"}]`, validTimeouts, validHealth, validPolicy), "id"},
		{"path in url", doc(`"workers":[{"id":"a","url":"http://127.0.0.1:8001/v1"}]`, validTimeouts, validHealth, validPolicy), "path"},
		{"ftp url", doc(`"workers":[{"id":"a","url":"ftp://127.0.0.1:8001"}]`, validTimeouts, validHealth, validPolicy), "http"},
		{"relative url", doc(`"workers":[{"id":"a","url":"/v1"}]`, validTimeouts, validHealth, validPolicy), "http"},
		{"user info", doc(`"workers":[{"id":"a","url":"http://user:pass@127.0.0.1:8001"}]`, validTimeouts, validHealth, validPolicy), "user info"},
		{"query", doc(`"workers":[{"id":"a","url":"http://127.0.0.1:8001?x=1"}]`, validTimeouts, validHealth, validPolicy), "query"},
		{"zero connect", doc(validWorkers, `"timeouts":{"connect":"0s","time_to_first_byte":"5s","idle":"30s"}`, validHealth, validPolicy), "timeouts.connect"},
		{"bad duration", doc(validWorkers, `"timeouts":{"connect":"soon","time_to_first_byte":"5s","idle":"30s"}`, validHealth, validPolicy), "timeouts.connect"},
		{"missing idle", doc(validWorkers, `"timeouts":{"connect":"1s","time_to_first_byte":"5s"}`, validHealth, validPolicy), "timeouts.idle"},
		{"negative idle", doc(validWorkers, `"timeouts":{"connect":"1s","time_to_first_byte":"5s","idle":"-1s"}`, validHealth, validPolicy), "timeouts.idle"},
		{"total timeout", doc(validWorkers, `"timeouts":{"connect":"1s","time_to_first_byte":"5s","idle":"30s","total":"1m"}`, validHealth, validPolicy), "unknown field"},
		{"worker state", doc(`"workers":[{"id":"a","url":"http://127.0.0.1:8001","state":"healthy"}]`, validTimeouts, validHealth, validPolicy), "unknown field"},
		{"missing health", doc(validWorkers, validTimeouts, validPolicy), "health.interval"},
		{"zero interval", doc(validWorkers, validTimeouts, `"health":{"interval":"0s","failures_to_eject":3,"successes_to_reinstate":2,"backoff":"5s"}`, validPolicy), "health.interval"},
		{"zero failures", doc(validWorkers, validTimeouts, `"health":{"interval":"1s","failures_to_eject":0,"successes_to_reinstate":2,"backoff":"5s"}`, validPolicy), "failures_to_eject"},
		{"unknown policy", doc(validWorkers, validTimeouts, validHealth, `"policy":"sticky"`), "policy"},
		{"empty policy", doc(validWorkers, validTimeouts, validHealth, `"policy":""`), "policy"},
		{"negative retries", doc(validWorkers, validTimeouts, validHealth, validPolicy, `"max_retries":-1`), "max_retries"},
		{"negative inflight", doc(validWorkers, validTimeouts, validHealth, validPolicy, `"max_inflight":-1`), "max_inflight"},
		{"zero chunks", doc(validWorkers, validTimeouts, validHealth, validPolicy, `"prefix":{"chunk_chars":0}`), "chunk_chars"},
		{"zero match", doc(validWorkers, validTimeouts, validHealth, validPolicy, `"prefix":{"min_match":0}`), "min_match"},
		{"negative slack", doc(validWorkers, validTimeouts, validHealth, validPolicy, `"prefix":{"affinity_slack":-1}`), "affinity_slack"},
		{"zero prefix ttl", doc(validWorkers, validTimeouts, validHealth, validPolicy, `"prefix":{"ttl":"0s"}`), "prefix.ttl"},
		{"zero hash chars", doc(validWorkers, validTimeouts, validHealth, validPolicy, `"prefix":{"hash_chars":0}`), "hash_chars"},
		{"negative load", doc(validWorkers, validTimeouts, validHealth, validPolicy, `"load":{"queue":-1}`), "load weights"},
		{"zero shutdown", doc(validWorkers, validTimeouts, validHealth, validPolicy, `"shutdown":"0s"`), "shutdown"},
		{"bad shutdown", doc(validWorkers, validTimeouts, validHealth, validPolicy, `"shutdown":"soon"`), "shutdown"},
		{"two objects", doc(validWorkers, validTimeouts, validHealth, validPolicy) + `{"workers":[]}`, "one JSON"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := Parse([]byte(tc.body))
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("err = %v, want substring %q", err, tc.want)
			}
		})
	}
}

const (
	validWorkers  = `"workers":[{"id":"a","url":"http://127.0.0.1:8001"}]`
	validTimeouts = `"timeouts":{"connect":"1s","time_to_first_byte":"5s","idle":"30s"}`
	validHealth   = `"health":{"interval":"1h","failures_to_eject":3,"successes_to_reinstate":2,"backoff":"5s"}`
	validPolicy   = `"policy":"roundrobin"`
)

func doc(parts ...string) string {
	return "{" + strings.Join(parts, ",") + "}"
}

func handConfig() Config {
	cfg, err := Parse([]byte(doc(validWorkers, validTimeouts, validHealth, validPolicy)))
	if err != nil {
		panic(err)
	}
	return cfg
}

func mustServer(t *testing.T, cfg Config) *Server {
	t.Helper()
	s, err := New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	s.obs.log = io.Discard
	return s
}

func TestParseShutdown(t *testing.T) {
	cfg, err := Parse([]byte(doc(validWorkers, validTimeouts, validHealth, validPolicy, `"shutdown":"12s"`)))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Shutdown != 12*time.Second {
		t.Fatalf("shutdown = %s", cfg.Shutdown)
	}
}

func decodeObject(t *testing.T, body []byte) map[string]json.RawMessage {
	t.Helper()
	dec := json.NewDecoder(bytes.NewReader(body))
	var m map[string]json.RawMessage
	if err := dec.Decode(&m); err != nil {
		t.Fatalf("body %s: %v", body, err)
	}
	if dec.More() {
		t.Fatalf("trailing data in %s", body)
	}
	return m
}

func jsonString(t *testing.T, raw json.RawMessage) string {
	t.Helper()
	var s string
	if err := json.Unmarshal(raw, &s); err != nil {
		t.Fatal(err)
	}
	return s
}
