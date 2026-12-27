"""Head-to-Head Calibration & AUROC Comparison of World Models on v5.1 Balanced Held-Out Val Set.

Compares Base Qwen3-8B (untrained), PsyForesight v2 WM, CL-DWM v5.0 (curated), and CL-DWM v5.1
on the exact same held-out scenario-isolated validation split (`cldwm_v51_heldout_val.jsonl`).
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Any, Dict

import torch

SRC_V2_DIR = Path(__file__).resolve().parent.parent / "src"
SRC_V51_DIR = Path(__file__).resolve().parent
for _p in (SRC_V2_DIR, SRC_V51_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common import QWEN3_8B_PATH, read_jsonl, set_seed, write_json  # noqa: E402
from llm_engine import LocalLLMEngine  # noqa: E402
from train_cldwm_v51 import _prepare_wm_example, evaluate_cldwm_v51  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--val-file", type=str, required=True)
    parser.add_argument("--base-model", type=str, default=QWEN3_8B_PATH)
    parser.add_argument("--adapters", type=str, required=True, help="Comma-separated name=path pairs (empty path = base model)")
    parser.add_argument("--output-json", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--max-length", type=int, default=2048)
    args = parser.parse_args()

    set_seed(42)
    val_raw = read_jsonl(Path(args.val_file))
    val_rows = [r if "messages" in r else _prepare_wm_example(r) for r in val_raw]
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        results = json.loads(out_path.read_text(encoding="utf-8"))
        results.setdefault("models", {})
    else:
        results = {"val_file": args.val_file, "n_val": len(val_rows), "models": {}}

    for spec in args.adapters.split(","):
        spec = spec.strip()
        if not spec:
            continue
        name, _, path_str = spec.partition("=")
        name = name.strip()
        path_str = path_str.strip()
        if name in results["models"]:
            print(f"[cldwm_cmp] Skipping {name}: already cached.", flush=True)
            continue
        if path_str and not Path(path_str).exists():
            print(f"[cldwm_cmp] Skipping {name}: missing {path_str}", flush=True)
            continue
        print(f"[cldwm_cmp] Evaluating {name} ({path_str or 'base'}) on {len(val_rows)} val items...", flush=True)
        eng = LocalLLMEngine(
            args.base_model,
            device=args.device,
            adapter_dir=path_str or None,
        )
        metrics = evaluate_cldwm_v51(eng, val_rows, max_length=args.max_length)
        results["models"][name] = metrics
        write_json(out_path, results)
        print(
            f"[cldwm_cmp] {name} | mean_AUROC={metrics['mean_auroc']} | AUROC={metrics['auroc']} | "
            f"Brier={ {k: v['brier'] for k, v in metrics['calibration_full'].items()} } | "
            f"ECE={ {k: v['ece_10'] for k, v in metrics['calibration_full'].items()} }",
            flush=True,
        )
        del eng
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"[cldwm_cmp] Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
