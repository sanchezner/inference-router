import os
import sys
from functools import partial
from pathlib import Path


def engine_root() -> Path:
    env = os.environ.get("INFERENCE_ENGINE")
    if env:
        return Path(env).expanduser().resolve()
    return Path(__file__).resolve().parents[2] / "inference-engine"


def add_engine_path(root: Path | None = None) -> Path:
    root = engine_root() if root is None else root
    if not (root / "engine" / "sched" / "engine_core.py").is_file():
        raise FileNotFoundError(f"engine repo not found at {root}")
    path = str(root)
    if path not in sys.path:
        sys.path.insert(0, path)
    return root


def load_worker_engine(model, device, dtype_name, pages, block_size, max_batch, max_waiting, graphs):
    add_engine_path()

    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    from engine.config import ModelConfig
    from engine.kv.prefix_cache import attach_prefix_cache
    from engine.model import RopeTables
    from engine.paged import forward_paged, forward_paged_batch, new_page_pool
    from engine.sched.engine_core import EngineCore
    from engine.weights import Weights

    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[dtype_name]
    cfg = ModelConfig.from_json(hf_hub_download(model, "config.json", local_files_only=True))
    weights = Weights.from_safetensors(
        hf_hub_download(model, "model.safetensors", local_files_only=True),
        cfg,
        device=device,
        dtype=dtype,
    )
    rope = RopeTables.build(cfg, device=weights.embed.device)
    pool = new_page_pool(cfg, pages, block_size, device=device, dtype=dtype)
    attach_prefix_cache(pool, model)
    engine = EngineCore(
        partial(forward_paged, weights, cfg, rope),
        partial(forward_paged_batch, weights, cfg, rope),
        pool,
        max_batch,
        max_waiting=max_waiting,
        graphs=graphs,
    )
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    return engine, tokenizer, cfg
