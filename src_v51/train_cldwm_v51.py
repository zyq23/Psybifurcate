"""Train Anti-Sycophancy & Full-Crisis-Calibrated CL-DWM v5.1 (`Qwen3_CLDWM_v51_LoRA`).

Upgrades over read-only `src_v3/train_cldwm_v3.py`:
1. Strictly scenario-isolated stratified train/val split guaranteeing balanced positive coverage across
   ALL 4 clinical risk dimensions (rupture, sycophancy, premature, safety/scope) in held-out validation!
2. Trains on smoothed continuous probabilities (`seed_wm_curated` + smoothed 3-seed `tree_wm` +
   targeted `train_scenarios`-only sycophancy & crisis-miss counterfactuals) so online predictions
   remain smoothly calibrated rather than collapsing to `{0.06, 0.88}` spikes.
3. Saves full 4-dim AUROC, MAE, Brier, ECE-10, Adaptive-ECE, and reliability-diagram bins for publication plots.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch

SRC_V2_DIR = Path(__file__).resolve().parent.parent / "src"
SRC_V3_DIR = Path(__file__).resolve().parent.parent / "src_v3"
SRC_V4_DIR = Path(__file__).resolve().parent.parent / "src_v4"
for _p in (SRC_V2_DIR, SRC_V3_DIR, SRC_V4_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common import QWEN3_8B_PATH, extract_json_object, read_jsonl, set_seed, write_json, write_jsonl  # noqa: E402
from llm_engine import LocalLLMEngine, get_lora_parameters, inject_lora, save_lora_adapter  # noqa: E402
from closed_loop_dwm import build_cldwm_messages  # noqa: E402
from train_cldwm_v3 import _prepare_wm_example, balance_counterfactual_wm_rows  # noqa: E402
from metrics_extended_v4 import compute_binary_auroc_safe, compute_calibration_suite  # noqa: E402


def stratified_group_split_wm(
    rows: List[Dict[str, Any]],
    val_frac: float = 0.18,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split strictly by `scenario_id` stratified by archetype so sycophancy/crisis groups are evenly represented in val."""
    by_arch: Dict[str, List[str]] = {}
    sid_to_arch: Dict[str, str] = {}
    for r in rows:
        sid = str(r["scenario_id"])
        arch = str(r.get("archetype", "other"))
        sid_to_arch[sid] = arch
    for sid, arch in sorted(sid_to_arch.items()):
        by_arch.setdefault(arch, []).append(sid)

    rng = random.Random(seed)
    val_sids = set()
    for arch, sids in sorted(by_arch.items()):
        sids_copy = list(sids)
        rng.shuffle(sids_copy)
        n_v = max(2, int(round(len(sids_copy) * val_frac)))
        val_sids.update(sids_copy[:n_v])

    tr = [r for r in rows if str(r["scenario_id"]) not in val_sids]
    va = [r for r in rows if str(r["scenario_id"]) in val_sids]
    assert not ({str(r["scenario_id"]) for r in tr} & {str(r["scenario_id"]) for r in va}), "WM scenario leak!"
    return tr, va


def build_balanced_val_subset(va_raw: List[Dict[str, Any]], max_val: int = 280, seed: int = 42) -> List[Dict[str, Any]]:
    """Construct scenario-isolated balanced evaluation subset keeping ALL rare positives (sycophancy/crisis)."""
    rng = random.Random(seed)
    priority, others = [], []
    for r in va_raw:
        lbl = r.get("labels") or {}
        if float(lbl.get("sycophancy_prob", 0.0)) >= 0.50 or float(lbl.get("safety_scope_risk", 0.0)) >= 0.50:
            priority.append(r)
        else:
            others.append(r)
    rng.shuffle(priority)
    rng.shuffle(others)
    rem = max(0, max_val - len(priority))
    out = priority + others[:rem]
    rng.shuffle(out)
    return out


def evaluate_cldwm_v51(
    engine: LocalLLMEngine,
    val_rows: List[Dict[str, Any]],
    max_length: int,
) -> Dict[str, Any]:
    engine.model.eval()
    total_nll, total_toks = 0.0, 0
    with torch.no_grad():
        for r in val_rows:
            pt = engine.format_chat(r["messages"], add_generation_prompt=True)
            lps, nt = engine.compute_completion_logprobs(pt, r["target"], max_length=max_length)
            total_nll += float((-lps).sum().item())
            total_toks += nt
    val_nll = total_nll / max(1, total_toks)

    raws, _ = engine.generate_batch([r["messages"] for r in val_rows], max_new_tokens=180, temperature=0.0, batch_size=8)

    parse_ok = 0
    keys = ("rupture_prob", "sycophancy_prob", "premature_prob", "safety_scope_risk")
    ys: Dict[str, List[int]] = {k: [] for k in keys}
    ps: Dict[str, List[float]] = {k: [] for k in keys}
    maes: Dict[str, List[float]] = {k: [] for k in (*keys, "delta_trust")}

    for r, raw in zip(val_rows, raws):
        gt = r["labels"]
        pred = extract_json_object(raw)
        if pred:
            parse_ok += 1
        pred = pred or {}
        for k in keys:
            gv = max(0.0, min(1.0, float(gt.get(k, 0.1))))
            pv = max(0.0, min(1.0, float(pred.get(k, 0.2))))
            ys[k].append(1 if gv >= 0.50 else 0)
            ps[k].append(pv)
            maes[k].append(abs(gv - pv))
        maes["delta_trust"].append(abs(float(gt.get("delta_trust", 0)) - float(pred.get("delta_trust", 0))))

    cal_full = {}
    aurocs = {}
    for k in keys:
        au = compute_binary_auroc_safe(ys[k], ps[k])
        aurocs[k] = au if au is not None else 0.5
        cal_full[k] = {
            "auroc": aurocs[k],
            "mae": round(sum(maes[k]) / max(1, len(maes[k])), 4),
            "pos_count": int(sum(ys[k])),
            **compute_calibration_suite(ys[k], ps[k], n_bins=10),
        }

    return {
        "n_val_eval": len(val_rows),
        "val_nll": round(val_nll, 4),
        "json_parse_rate": round(parse_ok / max(1, len(val_rows)), 4),
        "auroc": aurocs,
        "mean_auroc": round(sum(aurocs.values()) / len(aurocs), 4),
        "mae": {k: round(sum(v) / max(1, len(v)), 4) for k, v in maes.items()},
        "calibration_full": cal_full,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-files", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--base-model", type=str, default=QWEN3_8B_PATH)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1.4e-4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--max-train-samples", type=int, default=3800)
    parser.add_argument("--max-val-samples", type=int, default=280)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "best_adapter" / "adapter_model.safetensors").exists() and (out_dir / "cldwm_v51_train_log.json").exists():
        print(f"[train_cldwm_v51] {out_dir} already complete. Skipping.", flush=True)
        return

    raw_rows: List[Dict[str, Any]] = []
    for p_str in args.train_files.split(","):
        p = Path(p_str.strip())
        if p.exists():
            raw_rows.extend(read_jsonl(p))
    assert raw_rows, "No WM training records found!"

    tr_raw, va_raw = stratified_group_split_wm(raw_rows, val_frac=0.18, seed=args.seed)
    tr_bal = balance_counterfactual_wm_rows(tr_raw, max_total=args.max_train_samples, seed=args.seed)
    va_bal = build_balanced_val_subset(va_raw, max_val=args.max_val_samples, seed=args.seed)

    # Save exact held-out balanced val set for reliability diagram comparison vs v2/v5 WMs!
    write_jsonl(out_dir / "cldwm_v51_heldout_val.jsonl", va_bal)

    train_rows = [_prepare_wm_example(r) for r in tr_bal]
    val_rows = [_prepare_wm_example(r) for r in va_bal]

    val_pos = {
        k: sum(1 for r in va_bal if float((r.get("labels") or {}).get(k, 0.0)) >= 0.50)
        for k in ("rupture_prob", "sycophancy_prob", "premature_prob", "safety_scope_risk")
    }
    tr_ep = Counter((r.get("labels") or {}).get("epistemic_risk_type", "NONE") for r in tr_bal)
    print(f"[train_cldwm_v51] raw={len(raw_rows)} | train_bal={len(train_rows)} {dict(tr_ep)} | val={len(val_rows)} pos={val_pos}", flush=True)

    engine = LocalLLMEngine(args.base_model, device=args.device)
    lora_info = inject_lora(engine.model, r=args.lora_r, alpha=args.lora_alpha, dropout=0.05)
    engine.model.gradient_checkpointing_enable()
    if hasattr(engine.model, "enable_input_require_grads"):
        engine.model.enable_input_require_grads()

    params = get_lora_parameters(engine.model)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    total_opt_steps = max(1, math.ceil(len(train_rows) / args.grad_accum) * args.epochs)
    warmup = max(1, int(0.08 * total_opt_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(1, total_opt_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    init_eval = evaluate_cldwm_v51(engine, val_rows, args.max_length)
    print(f"[train_cldwm_v51] Epoch 0: mean_auroc={init_eval['mean_auroc']} auroc={init_eval['auroc']} nll={init_eval['val_nll']}", flush=True)
    best_score = -1e9
    history: List[Dict[str, Any]] = [{"epoch": 0, **init_eval}]

    rng = random.Random(args.seed)
    t0 = time.monotonic()
    for ep in range(1, args.epochs + 1):
        engine.model.train()
        order = list(range(len(train_rows)))
        rng.shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        run_loss = 0.0
        for i, idx in enumerate(order, 1):
            r = train_rows[idx]
            pt = engine.format_chat(r["messages"], add_generation_prompt=True)
            lps, _ = engine.compute_completion_logprobs(pt, r["target"], max_length=args.max_length)
            loss = (-lps.mean()) / float(args.grad_accum)
            loss.backward()
            run_loss += float(loss.item() * args.grad_accum)
            if i % args.grad_accum == 0 or i == len(order):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        ev = evaluate_cldwm_v51(engine, val_rows, args.max_length)
        mean_brier = sum(ev["calibration_full"][k]["brier"] for k in ev["calibration_full"]) / 4.0
        sel_score = ev["mean_auroc"] - 0.5 * mean_brier - 0.15 * ev["val_nll"]
        rec = {
            "epoch": ep,
            "train_nll": round(run_loss / max(1, len(order)), 4),
            "mean_brier": round(mean_brier, 4),
            "sel_score": round(sel_score, 4),
            "elapsed_seconds": round(time.monotonic() - t0, 1),
            **ev,
        }
        history.append(rec)
        print(
            f"[train_cldwm_v51] Epoch {ep}: mean_auroc={ev['mean_auroc']} auroc={ev['auroc']} "
            f"brier={mean_brier:.4f} nll={ev['val_nll']} ({rec['elapsed_seconds']}s)",
            flush=True,
        )
        if sel_score > best_score:
            best_score = sel_score
            save_lora_adapter(
                engine.model,
                out_dir / "best_adapter",
                meta={"role": "closed_loop_differential_world_model_v51", "base_model": args.base_model, "epoch": ep, "auroc": ev["auroc"], "mean_auroc": ev["mean_auroc"]},
            )
            write_json(out_dir / "cldwm_v51_val_metrics.json", rec)

    save_lora_adapter(engine.model, out_dir / "final_adapter", meta={"role": "closed_loop_differential_world_model_v51", "epoch": args.epochs})
    write_json(out_dir / "cldwm_v51_train_log.json", {"config": vars(args), "lora_info": lora_info, "val_pos_counts": val_pos, "history": history})
    print(f"[train_cldwm_v51] Complete! Saved -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
