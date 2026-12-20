package router

import (
	"context"
	"errors"
	"net"
	"net/http"
	"time"
)

func Serve(ln net.Listener, handler http.Handler, shutdown time.Duration, stop <-chan struct{}) error {
	srv := &http.Server{
		Handler:           handler,
		ReadHeaderTimeout: 10 * time.Second,
	}
	serveDone := make(chan error, 1)
	go func() { serveDone <- srv.Serve(ln) }()

	select {
	case err := <-serveDone:
		if errors.Is(err, http.ErrServerClosed) {
			return nil
		}
		return err
	case <-stop:
	}

	ctx, cancel := context.WithTimeout(context.Background(), shutdown)
	defer cancel()
	shutErr := srv.Shutdown(ctx)
	if shutErr != nil {
		_ = srv.Close()
	}
	serveErr := <-serveDone
	if shutErr != nil && !errors.Is(shutErr, context.DeadlineExceeded) {
		return shutErr
	}
	if errors.Is(serveErr, http.ErrServerClosed) {
		return nil
	}
	return serveErr
}
