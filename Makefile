.PHONY: check bench-overhead bench-policies bench-prefix bench-overload bench-drills bench-calibrate bench-real-policies bench-cpu-policies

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

bench-calibrate:
	../inference-engine/.venv/bin/python bench/scripts/calibrate.py

bench-real-policies:
	python3 bench/scripts/make_trace.py --self-check
	python3 bench/scripts/run_policies.py --testbed real --out bench/results/2026-12-23-policies-real.json --resume
	python3 bench/scripts/run_policies.py --testbed calibrated --calibration bench/calibration/5789cb0-rtx3070-wsl2.json --out bench/results/2026-12-23-policies-calibrated.json --resume
	python3 bench/scripts/run_policies.py --side-by-side bench/results/2026-12-23-policies-real.json bench/results/2026-12-23-policies-calibrated.json bench/results/2026-12-23-policies-side-by-side.json

bench-cpu-policies:
	python3 bench/scripts/make_trace.py --self-check
	python3 bench/scripts/run_policies.py --testbed real --device cpu --out bench/results/2026-12-23-policies-cpu.json --resume
