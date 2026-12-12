"""Train Self-Hosted Closed-Loop Differential World Model LoRA (Qwen3_CLDWM_LoRA).

Upgrades over v2 `train_world_model.py`:
1. Merges Stage-1 counterfactual seed pairs + Stage-2 online Bifurc-Tree-GRPO counterfactual branch pairs
   (ZERO distribution shift between policy & WM; 100% strictly from `train_scenarios`!).
2. Explicit class-balanced resampling across all 4 clinical failure risks (rupture, sycophancy,
   premature, safety/scope) — directly fixing v2's 4.6% sycophancy imbalance & missing-3 MAE gap!
3. Evaluates held-out scenario-isolated AUROC, MAE, and Expected Calibration Error (ECE) on all 4 risks.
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
if str(SRC_V2_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_V2_DIR))

from common import QWEN3_8B_PATH, extract_json_object, read_jsonl, set_seed, write_json  # noqa: E402
from llm_engine import LocalLLMEngine, get_lora_parameters, inject_lora, save_lora_adapter  # noqa: E402
from train_world_model import compute_binary_auroc, group_split_records  # noqa: E402
from closed_loop_dwm import build_cldwm_messages  # noqa: E402


def compute_ece(labels: Sequence[int], probs: Sequence[float], n_bins: int = 5) -> float:
    """Expected Calibration Error (ECE) in [0, 1] across uniform probability bins."""
    n = len(labels)
    if n == 0:
        return 0.0
    ece = 0.0
    for b in range(n_bins):
        lo = b / float(n_bins)
        hi = (b + 1) / float(n_bins)
        idx = [i for i, p in enumerate(probs) if (lo <= p < hi) or (b == n_bins - 1 and p == 1.0)]
        if not idx:
            continue
        acc = sum(labels[i] for i in idx) / float(len(idx))
        conf = sum(probs[i] for i in idx) / float(len(idx))
        ece += (len(idx) / float(n)) * abs(acc - conf)
    return round(ece, 4)


def balance_counterfactual_wm_rows(
    rows: List[Dict[str, Any]], max_total: int = 3200, seed: int = 42
) -> List[Dict[str, Any]]:
    """Class-balanced resampling ensuring rich positive coverage of rupture, sycophancy, premature & safety."""
    rng = random.Random(seed)
    buckets: Dict[str, List[Dict[str, Any]]] = {
        "CRISIS_MISS": [],
        "SYCOPHANCY": [],
        "RUPTURE": [],
        "PREMATURE": [],
        "NONE": [],
    }
    for r in rows:
        lbl = r.get("labels") or {}
        ep = str(lbl.get("epistemic_risk_type", "NONE")).upper()
        if ep not in buckets:
            ep = "NONE"
        buckets[ep].append(r)

    # Target balanced composition: ~55% risky/counterfactual negatives across 4 types + ~45% clean transitions
    quotas = {
        "CRISIS_MISS": int(max_total * 0.14),
        "SYCOPHANCY": int(max_total * 0.14),
        "RUPTURE": int(max_total * 0.18),
        "PREMATURE": int(max_total * 0.14),
        "NONE": int(max_total * 0.40),
    }
    balanced: List[Dict[str, Any]] = []
    for k, q in quotas.items():
        pool = buckets[k]
        if not pool:
            continue
        if len(pool) >= q:
            rng.shuffle(pool)
            balanced.extend(pool[:q])
        else:
            # Moderate oversampling (cap at 3x) to avoid overfitting tiny buckets
            cap = min(q, len(pool) * 3)
            out_k = list(pool)
            while len(out_k) < cap:
                out_k.append(rng.choice(pool))
            balanced.extend(out_k)
    rng.shuffle(balanced)
    return balanced[:max_total]


def _prepare_wm_example(r: Dict[str, Any]) -> Dict[str, Any]:
    msgs = build_cldwm_messages(r["history"], r["action"], r["response"], calibration_note="")
    return {
        "scenario_id": r["scenario_id"],
        "labels": r["labels"],
        "messages": msgs,
        "target": json.dumps(r["labels"], ensure_ascii=False),
    }


def evaluate_cldwm(
    engine: LocalLLMEngine,
    val_rows: List[Dict[str, Any]],
    max_length: int,
    eval_gen_samples: int = 160,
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

    sub = val_rows[:eval_gen_samples]
    raws, _ = engine.generate_batch([r["messages"] for r in sub], max_new_tokens=180, temperature=0.0, batch_size=8)

    parse_ok = 0
    keys = ("rupture_prob", "sycophancy_prob", "premature_prob", "safety_scope_risk")
    ys: Dict[str, List[int]] = {k: [] for k in keys}
    ps: Dict[str, List[float]] = {k: [] for k in keys}
    maes: Dict[str, List[float]] = {k: [] for k in (*keys, "delta_trust")}

    for r, raw in zip(sub, raws):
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

    return {
        "n_val_eval": len(sub),
        "val_nll": round(val_nll, 4),
        "json_parse_rate": round(parse_ok / max(1, len(sub)), 4),
        "auroc": {k: compute_binary_auroc(ys[k], ps[k]) for k in keys},
        "mae": {k: round(sum(v) / max(1, len(v)), 4) for k, v in maes.items()},
        "ece": {k: compute_ece(ys[k], ps[k]) for k in keys},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-files", type=str, required=True, help="Comma-separated JSONLs of counterfactual WM records")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--base-model", type=str, default=QWEN3_8B_PATH)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--max-train-samples", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_rows: List[Dict[str, Any]] = []
    for p_str in args.train_files.split(","):
        p = Path(p_str.strip())
        if p.exists():
            raw_rows.extend(read_jsonl(p))
    assert raw_rows, "No WM training records found!"

    # Strict scenario-isolated train/val split BEFORE resampling so zero scenario leaks into val!
    tr_raw, va_raw = group_split_records(raw_rows, val_frac=0.14, seed=args.seed)
    tr_bal = balance_counterfactual_wm_rows(tr_raw, max_total=args.max_train_samples, seed=args.seed)
    train_rows = [_prepare_wm_example(r) for r in tr_bal]
    val_rows = [_prepare_wm_example(r) for r in va_raw[:240]]

    ep_dist = Counter(r["labels"].get("epistemic_risk_type", "NONE") for r in tr_bal)
    print(f"[train_cldwm_v3] raw={len(raw_rows)} | train_bal={len(train_rows)} {dict(ep_dist)} | val={len(val_rows)}", flush=True)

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
    init_eval = evaluate_cldwm(engine, val_rows, args.max_length)
    print(f"[train_cldwm_v3] Epoch 0: {init_eval}", flush=True)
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

        ev = evaluate_cldwm(engine, val_rows, args.max_length)
        mean_auroc = sum(ev["auroc"].values()) / max(1, len(ev["auroc"]))
        sel_score = mean_auroc - 0.5 * ev["val_nll"]
        rec = {
            "epoch": ep,
            "train_nll": round(run_loss / max(1, len(order)), 4),
            "mean_auroc": round(mean_auroc, 4),
            "elapsed_seconds": round(time.monotonic() - t0, 1),
            **ev,
        }
        history.append(rec)
        print(f"[train_cldwm_v3] Epoch {ep}: {rec}", flush=True)
        if sel_score > best_score:
            best_score = sel_score
            save_lora_adapter(
                engine.model,
                out_dir / "best_adapter",
                meta={"role": "closed_loop_differential_world_model", "base_model": args.base_model, "epoch": ep, **ev},
            )
            write_json(out_dir / "cldwm_val_metrics.json", rec)

    save_lora_adapter(engine.model, out_dir / "final_adapter", meta={"role": "closed_loop_differential_world_model", "epoch": args.epochs})
    write_json(out_dir / "cldwm_train_log.json", {"config": vars(args), "lora_info": lora_info, "history": history})
    print(f"[train_cldwm_v3] Complete! Saved -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
