// Command mockworker serves the worker contract from a simulated engine.
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"net"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/sanchezner/inference-router/internal/clock"
	"github.com/sanchezner/inference-router/internal/mockworker"
)

func main() {
	if err := run(); err != nil {
		log.Fatal(err)
	}
}

func run() error {
	cfg := mockworker.DefaultConfig()
	addr := flag.String("addr", "127.0.0.1:8001", "listen address")
	drainTimeout := flag.Duration("drain-timeout", 30*time.Second, "longest wait for in-flight requests after SIGTERM")
	flag.StringVar(&cfg.ModelID, "model", cfg.ModelID, "model id requests must name")
	flag.IntVar(&cfg.BlockSize, "block-size", cfg.BlockSize, "tokens per KV block")
	flag.IntVar(&cfg.BlocksTotal, "blocks-total", cfg.BlocksTotal, "KV blocks in the pool")
	flag.IntVar(&cfg.MaxBatch, "max-batch", cfg.MaxBatch, "most sequences running at once")
	flag.IntVar(&cfg.QueueCap, "queue-cap", cfg.QueueCap, "most requests waiting; one more gets 429")
	flag.IntVar(&cfg.CacheBlocks, "cache-blocks", cfg.CacheBlocks, "blocks the prefix cache remembers; 0 turns it off")
	flag.IntVar(&cfg.CharsPerToken, "chars-per-token", cfg.CharsPerToken, "characters per simulated token")
	prefill := msFlag("prefill-ms-per-uncached-token", cfg.PrefillPerUncachedToken, "prefill cost per uncached prompt token")
	decodeBase := msFlag("decode-ms-base", cfg.DecodeBase, "fixed cost of one decode step")
	decodePerSeq := msFlag("decode-ms-per-running-seq", cfg.DecodePerRunningSeq, "decode step cost per running sequence")
	flag.Float64Var(&cfg.TimeScale, "time-scale", cfg.TimeScale, "simulated time runs this many times faster")
	flag.Uint64Var(&cfg.Seed, "seed", cfg.Seed, "seed for generated text and error injection")
	flag.IntVar(&cfg.DieAfter, "die-after", 0, "exit abruptly after this many generated tokens; 0 never")
	flag.Float64Var(&cfg.SlowFactor, "slow-factor", cfg.SlowFactor, "every step takes this many times longer")
	flag.Float64Var(&cfg.ErrorRate, "error-rate", 0, "chance an accepted request fails mid-stream")
	flag.BoolVar(&cfg.Hang, "hang", false, "accept connections and never answer")
	flag.BoolVar(&cfg.Reject429, "reject-429", false, "answer every completion with 429; health stays ok")
	flag.DurationVar(&cfg.StartupDelay, "startup-delay", 0, "report starting for this long")
	calibration := flag.String("calibration", "", "JSON file of fitted latency parameters; overrides the three latency flags")
	flag.Parse()
	cfg.PrefillPerUncachedToken = prefill()
	cfg.DecodeBase = decodeBase()
	cfg.DecodePerRunningSeq = decodePerSeq()
	if *calibration != "" {
		cal, err := mockworker.LoadCalibration(*calibration)
		if err != nil {
			return err
		}
		cfg = mockworker.ApplyCalibration(cfg, cal)
	}

	w, err := mockworker.New(cfg, clock.System{})
	if err != nil {
		return err
	}
	ln, err := net.Listen("tcp", *addr)
	if err != nil {
		return err
	}
	log.Printf("mockworker listening on %s", ln.Addr())

	ctx, stop := context.WithCancel(context.Background())
	defer stop()
	loopDone := make(chan error, 1)
	go func() { loopDone <- w.Run(ctx) }()

	srv := &http.Server{Handler: w.Handler(), ReadHeaderTimeout: 10 * time.Second}
	serveDone := make(chan error, 1)
	go func() { serveDone <- srv.Serve(ln) }()

	sigs := make(chan os.Signal, 1)
	signal.Notify(sigs, syscall.SIGTERM, syscall.SIGINT)
	defer signal.Stop(sigs)

	select {
	case <-w.Dead():
		log.Printf("die-after reached; exiting")
		os.Exit(1)
	case err := <-serveDone:
		return err
	case err := <-loopDone:
		return fmt.Errorf("engine loop stopped: %w", err)
	case <-sigs:
	}

	log.Printf("draining")
	drainCtx, cancel := context.WithTimeout(context.Background(), *drainTimeout)
	defer cancel()
	if err := w.Drain(drainCtx); err != nil {
		return err
	}
	select {
	case <-w.Drained():
	case <-drainCtx.Done():
		log.Printf("drain timed out; dropping in-flight requests")
	}
	// stopping the loop first drops any stream still open, so Shutdown has nothing left to wait for
	stop()
	<-loopDone
	shutdownCtx, cancelShutdown := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancelShutdown()
	return srv.Shutdown(shutdownCtx)
}

// a float flag in milliseconds, read back as a Duration
func msFlag(name string, def time.Duration, usage string) func() time.Duration {
	v := flag.Float64(name, float64(def)/float64(time.Millisecond), usage+" (ms)")
	return func() time.Duration { return time.Duration(*v * float64(time.Millisecond)) }
}
