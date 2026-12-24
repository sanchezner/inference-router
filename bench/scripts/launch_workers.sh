#!/usr/bin/env bash
# Start N engine workers on consecutive ports with a bounded page pool.
# Memory is predictable because every worker gets the same explicit --pages.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
ENGINE="${INFERENCE_ENGINE:-$ROOT/../inference-engine}"
PYTHON="${WORKER_PYTHON:-$ENGINE/.venv/bin/python}"
STATE_DIR="${WORKER_STATE_DIR:-/tmp/inference-router-workers}"
PAGES="${PAGES:-384}"
BLOCK_SIZE="${BLOCK_SIZE:-16}"
MAX_BATCH="${MAX_BATCH:-8}"
MAX_WAITING="${MAX_WAITING:-256}"
BASE_PORT="${BASE_PORT:-8101}"
MODEL="${MODEL:-HuggingFaceTB/SmolLM2-135M}"
DEVICE="${DEVICE:-}"
WARMUP="${WARMUP:-1}"

usage() {
  echo "usage: $0 start N | stop | status | urls | fit [max]" >&2
  exit 2
}

need_python() {
  if [[ ! -x "$PYTHON" ]]; then
    echo "engine python not found at $PYTHON" >&2
    exit 1
  fi
  if [[ ! -d "$ENGINE/engine" ]]; then
    echo "engine repo not found at $ENGINE" >&2
    exit 1
  fi
}

health_ok() {
  local port="$1"
  curl -sf "http://127.0.0.1:${port}/health" >/dev/null
}

wait_health() {
  local port="$1"
  local pid="$2"
  local i
  for i in $(seq 1 120); do
    if health_ok "$port"; then
      return 0
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "worker on port $port exited during startup" >&2
      cat "$STATE_DIR/worker-${port}.log" >&2 || true
      return 1
    fi
    sleep 0.5
  done
  echo "worker on port $port did not become healthy" >&2
  cat "$STATE_DIR/worker-${port}.log" >&2 || true
  return 1
}

warmup_worker() {
  local port="$1"
  local i
  for i in 1 2 3 4; do
    curl -sf "http://127.0.0.1:${port}/v1/completions" \
      -H 'Content-Type: application/json' \
      -d "{\"model\":\"${MODEL}\",\"prompt\":\"warmup-${port}-${i}\",\"max_tokens\":4,\"stream\":false}" \
      >/dev/null
  done
}

stop_workers() {
  if [[ -f "$STATE_DIR/pids" ]]; then
    local pid
    while read -r pid; do
      [[ -n "$pid" ]] || continue
      kill "$pid" 2>/dev/null || true
    done < "$STATE_DIR/pids"
    local i
    for i in $(seq 1 40); do
      local alive=0
      while read -r pid; do
        [[ -n "$pid" ]] || continue
        if kill -0 "$pid" 2>/dev/null; then
          alive=1
        fi
      done < "$STATE_DIR/pids"
      [[ "$alive" = 0 ]] && break
      sleep 0.25
    done
    while read -r pid; do
      [[ -n "$pid" ]] || continue
      kill -9 "$pid" 2>/dev/null || true
    done < "$STATE_DIR/pids"
  fi
  rm -rf "$STATE_DIR"
}

start_workers() {
  local n="$1"
  if [[ ! "$n" =~ ^[1-9][0-9]*$ ]]; then
    echo "N must be a positive integer" >&2
    exit 2
  fi
  need_python
  if [[ -f "$STATE_DIR/pids" ]]; then
    echo "workers already running; $0 stop first" >&2
    return 1
  fi
  mkdir -p "$STATE_DIR"
  : > "$STATE_DIR/pids"
  : > "$STATE_DIR/urls"
  local i port pid
  local device_args=()
  if [[ -n "$DEVICE" ]]; then
    device_args=(--device "$DEVICE")
  fi
  # One thread per CPU worker. Four PyTorch processes that each grab every core
  # make N=4 latency collapse; the GPU path does not need this.
  if [[ "$DEVICE" = cpu ]]; then
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
    export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
    export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
    export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
  fi
  for i in $(seq 0 $((n - 1))); do
    port=$((BASE_PORT + i))
    INFERENCE_ENGINE="$ENGINE" "$PYTHON" -m worker \
      --addr "127.0.0.1:${port}" \
      --model "$MODEL" \
      --pages "$PAGES" \
      --block-size "$BLOCK_SIZE" \
      --max-batch "$MAX_BATCH" \
      --max-waiting "$MAX_WAITING" \
      "${device_args[@]}" \
      >"$STATE_DIR/worker-${port}.log" 2>&1 &
    pid=$!
    echo "$pid" >> "$STATE_DIR/pids"
    if ! wait_health "$port" "$pid"; then
      return 1
    fi
    if [[ "$WARMUP" = 1 ]]; then
      if ! warmup_worker "$port"; then
        echo "worker on port $port failed warmup" >&2
        return 1
      fi
    fi
    echo "http://127.0.0.1:${port}" >> "$STATE_DIR/urls"
    echo "worker $i ready on http://127.0.0.1:${port} pages=${PAGES}"
  done
  echo "$n" > "$STATE_DIR/n"
  echo "$PAGES" > "$STATE_DIR/pages"
}

fit_workers() {
  local max="${1:-16}"
  need_python
  stop_workers
  local n=1
  local last=0
  while [[ "$n" -le "$max" ]]; do
    echo "fit: trying N=$n pages=$PAGES"
    if start_workers "$n"; then
      last=$n
      stop_workers
      n=$((n + 1))
    else
      stop_workers
      break
    fi
  done
  echo "fit: $last workers started with pages=$PAGES"
  echo "$last"
}

cmd="${1:-}"
case "$cmd" in
  start)
    [[ $# -eq 2 ]] || usage
    if ! start_workers "$2"; then
      stop_workers
      exit 1
    fi
    ;;
  stop)
    stop_workers
    ;;
  status)
    if [[ -f "$STATE_DIR/urls" ]]; then
      echo "running $(cat "$STATE_DIR/n") workers pages=$(cat "$STATE_DIR/pages")"
      cat "$STATE_DIR/urls"
    else
      echo "no workers"
      exit 1
    fi
    ;;
  urls)
    if [[ -f "$STATE_DIR/urls" ]]; then
      cat "$STATE_DIR/urls"
    else
      echo "no workers" >&2
      exit 1
    fi
    ;;
  fit)
    fit_workers "${2:-16}"
    ;;
  *)
    usage
    ;;
esac
