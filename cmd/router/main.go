package main

import (
	"errors"
	"flag"
	"log"
	"net"
	"os"
	"os/signal"
	"syscall"

	"github.com/sanchezner/inference-router/internal/router"
)

func main() {
	if err := run(); err != nil {
		log.Fatal(err)
	}
}

func run() error {
	configPath := flag.String("config", "", "path to the JSON config")
	addr := flag.String("addr", "127.0.0.1:8080", "listen address")
	flag.Parse()
	if *configPath == "" {
		return errors.New("-config is required")
	}
	cfg, err := router.Load(*configPath)
	if err != nil {
		return err
	}
	rt, err := router.New(cfg)
	if err != nil {
		return err
	}
	rt.Start()
	defer rt.Close()

	ln, err := net.Listen("tcp", *addr)
	if err != nil {
		return err
	}
	log.Printf("router listening on %s policy=%s workers=%d", ln.Addr(), cfg.Policy, len(cfg.Workers))

	sigs := make(chan os.Signal, 1)
	signal.Notify(sigs, syscall.SIGTERM, syscall.SIGINT)
	defer signal.Stop(sigs)
	stop := make(chan struct{})
	go func() {
		<-sigs
		log.Printf("shutting down")
		close(stop)
	}()
	return router.Serve(ln, rt.Handler(), cfg.Shutdown, stop)
}
