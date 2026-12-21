.PHONY: check bench-overhead bench-policies

check:
	@files=$$(gofmt -l .); \
	if [ -n "$$files" ]; then \
		echo "gofmt would change these files:"; \
		echo "$$files"; \
		exit 1; \
	fi
	go vet ./...
	go test -race ./...

bench-overhead:
	go run ./bench/overhead -out bench/results/2026-12-19-overhead.json

bench-policies:
	python3 bench/scripts/make_trace.py --self-check
	python3 bench/scripts/run_experiment.py --out bench/results/2026-12-20-policies.json
