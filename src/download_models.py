"""Download independent third/fourth-family models from ModelScope to /data/lzk/Models."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import List, Tuple

from modelscope.hub.snapshot_download import snapshot_download

DEFAULT_MODELS: List[Tuple[str, str]] = [
    (
        "Shanghai_AI_Laboratory/internlm3-8b-instruct",
        "/data/lzk/Models/Shanghai_AI_Laboratory/internlm3-8b-instruct",
    ),
    (
        "LLM-Research/gemma-3-12b-it",
        "/data/lzk/Models/LLM-Research/gemma-3-12b-it",
    ),
    (
        "01ai/Yi-1.5-9B-Chat",
        "/data/lzk/Models/01ai/Yi-1.5-9B-Chat",
    ),
]

OPTIONAL_MODELS: List[Tuple[str, str]] = [
    (
        "LLM-Research/gemma-2-9b-it",
        "/data/lzk/Models/LLM-Research/gemma-2-9b-it",
    ),
    (
        "Shanghai_AI_Laboratory/internlm2_5-20b-chat",
        "/data/lzk/Models/Shanghai_AI_Laboratory/internlm2_5-20b-chat",
    ),
]


def download_one(model_id: str, local_dir: str) -> str:
    dst = Path(local_dir)
    dst.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    print(f"[download_models] Downloading {model_id} -> {local_dir} ...", flush=True)
    out = snapshot_download(model_id=model_id, local_dir=str(dst))
    elapsed = time.monotonic() - t0
    print(f"[download_models] Done {model_id} in {elapsed:.1f}s -> {out}", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        type=str,
        default="",
        help="Comma-separated ModelScope IDs (default: InternLM3-8B, Gemma-3-12B, Yi-1.5-9B)",
    )
    parser.add_argument("--include-optional", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("MODELSCOPE_CACHE", "/data/lzk/Models/.modelscope_cache")
    if args.models.strip():
        targets = []
        for mid in [m.strip() for m in args.models.split(",") if m.strip()]:
            targets.append((mid, f"/data/lzk/Models/{mid}"))
    else:
        targets = list(DEFAULT_MODELS)
        if args.include_optional:
            targets.extend(OPTIONAL_MODELS)

    for mid, dst in targets:
        download_one(mid, dst)
    print("[download_models] All requested models ready.", flush=True)


if __name__ == "__main__":
    main()
