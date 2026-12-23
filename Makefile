.PHONY: check bench-overhead bench-policies bench-prefix bench-overload bench-drills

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

bench-prefix:
	python3 bench/scripts/make_trace.py --self-check
	python3 bench/scripts/run_prefix.py --resume --out bench/results/2026-12-22-prefix.json

bench-overload:
	python3 bench/scripts/make_trace.py --self-check
	python3 bench/scripts/run_overload.py --out bench/results/2026-12-22-overload.json

bench-drills:
	python3 bench/scripts/make_trace.py --self-check
	python3 bench/scripts/run_drills.py --self-check
	python3 bench/scripts/run_drills.py --out bench/results/2026-12-23-drills.json
