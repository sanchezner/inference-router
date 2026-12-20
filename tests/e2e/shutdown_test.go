package e2e_test

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/sanchezner/inference-router/internal/contract"
	"github.com/sanchezner/inference-router/internal/router"
)

func TestShutdownFinishesInflightAndRefusesNew(t *testing.T) {
	worker := startMock(t, mockConfig(), nil)
	cfg := routerConfig(t, time.Hour, time.Hour, time.Hour, 5*time.Second, worker.srv.URL)
	s, err := router.New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	stop := make(chan struct{})
	serveErr := make(chan error, 1)
	go func() { serveErr <- router.Serve(ln, s.Handler(), cfg.Shutdown, stop) }()
	base := "http://" + ln.Addr().String()
	waitHealth(t, base)

	resp := openStream(t, base)
	defer resp.Body.Close()
	waitStats(t, worker.srv.URL, func(st contract.Stats) bool { return st.BlocksFree < st.BlocksTotal })

	close(stop)
	waitRefused(t, base)
	worker.drive()
	finishHeldStream(t, resp)
	waitServe(t, serveErr)
}

func TestSIGTERMFinishesInflightAndRefusesNew(t *testing.T) {
	worker := startMock(t, mockConfig(), nil)
	cfgPath := writeRouterConfig(t, worker.srv.URL, "5s")
	bin := routerBinary(t)

	cmd := exec.Command(bin, "-config", cfgPath, "-addr", "127.0.0.1:0")
	out := &lockedBuf{}
	cmd.Stdout = out
	cmd.Stderr = out
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if cmd.Process != nil {
			_ = cmd.Process.Kill()
			_, _ = cmd.Process.Wait()
		}
	})
	base := waitListen(t, out, cmd)

	resp := openStream(t, base)
	defer resp.Body.Close()
	waitStats(t, worker.srv.URL, func(st contract.Stats) bool { return st.BlocksFree < st.BlocksTotal })

	if err := cmd.Process.Signal(syscall.SIGTERM); err != nil {
		t.Fatal(err)
	}
	waitRefused(t, base)
	worker.drive()
	finishHeldStream(t, resp)

	done := make(chan error, 1)
	go func() { done <- cmd.Wait() }()
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("router exit: %v\n%s", err, out.String())
		}
		cmd.Process = nil
	case <-time.After(5 * time.Second):
		t.Fatalf("router did not exit after SIGTERM\n%s", out.String())
	}
}

func TestShutdownLimitClosesAStuckStream(t *testing.T) {
	worker := startMock(t, mockConfig(), nil)
	cfg := routerConfig(t, time.Hour, time.Hour, time.Hour, 40*time.Millisecond, worker.srv.URL)
	s, err := router.New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	stop := make(chan struct{})
	serveErr := make(chan error, 1)
	go func() { serveErr <- router.Serve(ln, s.Handler(), cfg.Shutdown, stop) }()
	base := "http://" + ln.Addr().String()
	waitHealth(t, base)

	resp := openStream(t, base)
	defer resp.Body.Close()
	waitStats(t, worker.srv.URL, func(st contract.Stats) bool { return st.BlocksFree < st.BlocksTotal })

	close(stop)
	waitServe(t, serveErr)
	if _, err := io.Copy(io.Discard, resp.Body); err == nil {
		t.Fatal("stuck stream finished cleanly after the shutdown limit")
	}
}

func openStream(t *testing.T, base string) *http.Response {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	t.Cleanup(cancel)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, base+"/v1/completions", strings.NewReader(completionBody(t, true)))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		t.Fatalf("status %d body %s", resp.StatusCode, b)
	}
	return resp
}

func finishHeldStream(t *testing.T, resp *http.Response) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	events, errs := readEvents(ctx, resp.Body)
	for {
		select {
		case ev := <-events:
			if ev.Kind == contract.KindDone {
				return
			}
		case err := <-errs:
			t.Fatalf("in-flight stream ended during shutdown: %v", err)
		case <-ctx.Done():
			t.Fatal("in-flight stream did not finish during shutdown")
		}
	}
}

func waitServe(t *testing.T, serveErr <-chan error) {
	t.Helper()
	select {
	case err := <-serveErr:
		if err != nil {
			t.Fatal(err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("serve did not return")
	}
}

func waitHealth(t *testing.T, base string) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for {
		resp, err := http.Get(base + "/health")
		if err == nil {
			resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				return
			}
		}
		if time.Now().After(deadline) {
			t.Fatalf("router never became healthy: %v", err)
		}
		runtime.Gosched()
	}
}

func waitRefused(t *testing.T, base string) {
	t.Helper()
	client := &http.Client{Transport: &http.Transport{DisableKeepAlives: true}}
	deadline := time.Now().Add(5 * time.Second)
	for {
		resp, err := client.Post(base+"/v1/completions", "application/json", strings.NewReader(completionBody(t, false)))
		if err != nil {
			return
		}
		resp.Body.Close()
		if time.Now().After(deadline) {
			t.Fatal("new request was still accepted after shutdown started")
		}
		runtime.Gosched()
	}
}

func waitListen(t *testing.T, out *lockedBuf, cmd *exec.Cmd) string {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for {
		if addr := listenAddr(out.String()); addr != "" {
			base := "http://" + addr
			resp, err := http.Get(base + "/health")
			if err == nil {
				resp.Body.Close()
				if resp.StatusCode == http.StatusOK {
					return base
				}
			}
		}
		if time.Now().After(deadline) {
			t.Fatalf("router never listened\n%s", out.String())
		}
		runtime.Gosched()
	}
}

func listenAddr(log string) string {
	const prefix = "router listening on "
	for _, line := range strings.Split(log, "\n") {
		i := strings.Index(line, prefix)
		if i < 0 {
			continue
		}
		rest := line[i+len(prefix):]
		addr, _, _ := strings.Cut(rest, " ")
		if addr != "" {
			return addr
		}
	}
	return ""
}

func writeRouterConfig(t *testing.T, workerURL, shutdown string) string {
	t.Helper()
	quoted, err := json.Marshal(workerURL)
	if err != nil {
		t.Fatal(err)
	}
	body := fmt.Sprintf(
		`{"workers":[{"id":"w0","url":%s}],"timeouts":{"connect":"1s","time_to_first_byte":"5s","idle":"30s"},"health":{"interval":"1h","failures_to_eject":3,"successes_to_reinstate":2,"backoff":"5s"},"policy":"roundrobin","shutdown":%q}`,
		quoted, shutdown,
	)
	path := filepath.Join(t.TempDir(), "router.json")
	if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

func routerBinary(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	bin := filepath.Join(dir, "router")
	cmd := exec.Command("go", "build", "-o", bin, "github.com/sanchezner/inference-router/cmd/router")
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("go build: %v\n%s", err, out)
	}
	return bin
}

type lockedBuf struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (b *lockedBuf) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.Write(p)
}

func (b *lockedBuf) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.String()
}
