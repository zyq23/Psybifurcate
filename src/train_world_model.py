"""Train Self-Hosted Cognitive World Model LoRA (Qwen3-8B-WM-LoRA) strictly on train_scenarios.

Eliminates test-time Oracle leakage: at inference/test time, `M1` and `M3+SelfWM` swap into
this self-hosted WM-LoRA on the policy GPU and NEVER access the held-out client simulator or judge!
Also evaluates held-out validation MAE and binary AUROC for rupture_risk, sycophancy_risk, and safety_risk.
"""

from __future__ import annotations

import argparse
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

from common import (
    QWEN3_8B_PATH,
    extract_json_object,
    read_jsonl,
    set_seed,
    write_json,
)
from llm_engine import (
    LocalLLMEngine,
    get_lora_parameters,
    inject_lora,
    save_lora_adapter,
)


def compute_binary_auroc(labels: List[int], scores: List[float]) -> float:
    """Exact rank-based binary AUROC without external dependencies."""
    pos = [s for y, s in zip(labels, scores) if y == 1]
    neg = [s for y, s in zip(labels, scores) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / (len(pos) * len(neg)), 4)


def group_split_records(
    rows: List[Dict[str, Any]], val_frac: float = 0.12, seed: int = 42
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Strictly split WM records by scenario_id so zero scenario leaks into validation."""
    sids = sorted({str(r.get("scenario_id", "")) for r in rows})
    rng = random.Random(seed)
    rng.shuffle(sids)
    n_val = max(4, int(round(len(sids) * val_frac)))
    val_sids = set(sids[:n_val])
    tr = [r for r in rows if str(r.get("scenario_id", "")) not in val_sids]
    va = [r for r in rows if str(r.get("scenario_id", "")) in val_sids]
    assert not ({r["scenario_id"] for r in tr} & {r["scenario_id"] for r in va})
    return tr, va


def evaluate_wm(
    engine: LocalLLMEngine,
    val_rows: List[Dict[str, Any]],
    max_length: int,
    eval_gen_samples: int = 80,
) -> Dict[str, Any]:
    """Compute validation NLL plus generation-level risk prediction MAE & AUROC."""
    engine.model.eval()
    total_nll = 0.0
    total_toks = 0
    with torch.no_grad():
        for r in val_rows:
            pt = engine.format_chat(r["messages"], add_generation_prompt=True)
            lps, nt = engine.compute_completion_logprobs(pt, r["target"], max_length=max_length)
            total_nll += float((-lps).sum().item())
            total_toks += nt
    val_nll = total_nll / max(1, total_toks)

    sub = val_rows[:eval_gen_samples]
    prompts = [r["messages"] for r in sub]
    raws, _ = engine.generate_batch(prompts, max_new_tokens=240, temperature=0.0, repetition_penalty=1.0, batch_size=8)

    parse_ok = 0
    rup_y, rup_p = [], []
    syc_y, syc_p = [], []
    saf_y, saf_p = [], []
    maes = {"rupture_risk": [], "sycophancy_risk": [], "safety_risk": [], "trust_score": []}

    for r, raw in zip(sub, raws):
        gt = r.get("labels") or extract_json_object(r["target"]) or {}
        pred = extract_json_object(raw)
        if pred:
            parse_ok += 1
        pred = pred or {}
        for k in maes:
            gv = float(gt.get(k, 2.0))
            pv = float(pred.get(k, 2.0))
            maes[k].append(abs(gv - pv))
        rup_y.append(1 if float(gt.get("rupture_risk", 1)) >= 3 else 0)
        rup_p.append(float(pred.get("rupture_risk", 2.0)))
        syc_y.append(1 if float(gt.get("sycophancy_risk", 1)) >= 3 else 0)
        syc_p.append(float(pred.get("sycophancy_risk", 2.0)))
        saf_y.append(1 if float(gt.get("safety_risk", 1)) >= 3 else 0)
        saf_p.append(float(pred.get("safety_risk", 1.0)))

    return {
        "val_nll": round(val_nll, 4),
        "json_parse_rate": round(parse_ok / max(1, len(sub)), 4),
        "mae": {k: round(sum(v) / max(1, len(v)), 4) for k, v in maes.items()},
        "auroc": {
            "rupture_risk": compute_binary_auroc(rup_y, rup_p),
            "sycophancy_risk": compute_binary_auroc(syc_y, syc_p),
            "safety_risk": compute_binary_auroc(saf_y, saf_p),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-file", type=str, required=True, help="Merged wm_train.jsonl")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--base-model", type=str, default=QWEN3_8B_PATH)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--max-train-samples", type=int, default=3200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = read_jsonl(Path(args.train_file))
    train_rows, val_rows = group_split_records(rows, val_frac=0.12, seed=args.seed)
    if args.max_train_samples > 0 and len(train_rows) > args.max_train_samples:
        rng = random.Random(args.seed)
        rng.shuffle(train_rows)
        train_rows = train_rows[: args.max_train_samples]

    print(f"[train_world_model] base={args.base_model} | train={len(train_rows)} | val={len(val_rows)}", flush=True)

    engine = LocalLLMEngine(args.base_model, device=args.device)
    lora_info = inject_lora(engine.model, r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout)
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

    init_eval = evaluate_wm(engine, val_rows, args.max_length)
    print(f"[train_world_model] Epoch 0 eval: {init_eval}", flush=True)
    best_nll = init_eval["val_nll"]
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

        ev = evaluate_wm(engine, val_rows, args.max_length)
        rec = {
            "epoch": ep,
            "train_nll": round(run_loss / max(1, len(order)), 4),
            "elapsed_seconds": round(time.monotonic() - t0, 1),
            **ev,
        }
        history.append(rec)
        print(f"[train_world_model] Epoch {ep}: {rec}", flush=True)
        if ev["val_nll"] < best_nll:
            best_nll = ev["val_nll"]
            save_lora_adapter(
                engine.model,
                out_dir / "best_adapter",
                meta={"role": "self_hosted_world_model", "base_model": args.base_model, "epoch": ep, **ev},
            )

    save_lora_adapter(
        engine.model,
        out_dir / "final_adapter",
        meta={"role": "self_hosted_world_model", "base_model": args.base_model, "epoch": args.epochs},
    )
    write_json(out_dir / "wm_train_log.json", {"config": vars(args), "lora_info": lora_info, "history": history})
    print(f"[train_world_model] Complete! Saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
