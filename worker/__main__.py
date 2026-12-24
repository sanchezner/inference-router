import argparse
import signal
import sys
import time

from worker.load import add_engine_path, load_worker_engine
from worker.loop import EngineLoop
from worker.server import Worker, serve


def main(argv=None):
    parser = argparse.ArgumentParser(description="HTTP worker for one inference-engine process.")
    parser.add_argument("--addr", default="127.0.0.1:8001")
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    parser.add_argument("--device", default=None, help="cuda or cpu; default is cuda when it is available")
    parser.add_argument("--dtype", default=None, choices=("float32", "bfloat16"))
    parser.add_argument("--pages", type=int, default=512)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--max-batch", type=int, default=8)
    parser.add_argument("--max-waiting", type=int, default=256)
    parser.add_argument("--graphs", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args(argv)

    add_engine_path()
    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = args.dtype or ("bfloat16" if device == "cuda" else "float32")
    graphs = args.graphs if args.graphs is not None else device == "cuda"

    host, port_s = args.addr.rsplit(":", 1)
    port = int(port_s)

    engine, tokenizer, cfg = load_worker_engine(
        args.model, device, dtype, args.pages, args.block_size, args.max_batch, args.max_waiting, graphs,
    )
    loop = EngineLoop(engine)
    worker = Worker(loop, tokenizer, args.model, dtype, device, cfg.eos_token_ids)
    loop.on_fatal = worker.mark_fatal
    loop.start()
    server = serve(worker, host, port)
    worker.set_health("ok")
    print(f"worker listening on http://{host}:{port}", flush=True)

    stop = {"flag": False}

    def halt(signum, frame):
        stop["flag"] = True

    signal.signal(signal.SIGTERM, halt)
    signal.signal(signal.SIGINT, halt)
    while not stop["flag"] and worker.fatal is None:
        time.sleep(0.1)

    worker.set_health("draining")
    deadline = time.time() + 30
    while time.time() < deadline and not loop.idle():
        time.sleep(0.05)
    server.shutdown()
    loop.stop()
    if worker.fatal is not None:
        raise SystemExit(f"engine stopped: {worker.fatal}")


if __name__ == "__main__":
    sys.exit(main())
