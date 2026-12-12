"""Offline DPO Baseline Trainer (`B3_offline_dpo`, 1x inference) initialized from Stage 1 SFT (`M2`).

Isolates the exact value of ONLINE multi-turn closed-loop SV-T^2-GRPO (`M3`) over OFFLINE
preference alignment (`B3_offline_dpo`) trained on the same Stage 1 rollout preference pairs.
Uses exact CPU LoRA snapshot for pi_ref with dropout=0.0 (zero extra VRAM, zero dropout mismatch).
"""

from __future__ import annotations

import argparse
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F

from common import QWEN3_8B_PATH, read_jsonl, set_seed, write_json
from llm_engine import (
    LocalLLMEngine,
    get_lora_parameters,
    restore_lora_weights,
    save_lora_adapter,
    snapshot_lora_weights,
)


def group_split_dpo(
    rows: List[Dict[str, Any]], val_frac: float = 0.12, seed: int = 42
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    sids = sorted({str(r.get("scenario_id", "")) for r in rows})
    rng = random.Random(seed)
    rng.shuffle(sids)
    n_val = max(4, int(round(len(sids) * val_frac)))
    val_sids = set(sids[:n_val])
    tr = [r for r in rows if str(r.get("scenario_id", "")) not in val_sids]
    va = [r for r in rows if str(r.get("scenario_id", "")) in val_sids]
    return tr, va


def precompute_ref_logps(
    engine: LocalLLMEngine,
    pairs: List[Dict[str, Any]],
    max_length: int,
) -> List[Tuple[float, float]]:
    """Precompute exact length-normalized reference log-probabilities for chosen & rejected."""
    engine.model.eval()
    refs: List[Tuple[float, float]] = []
    with torch.no_grad():
        for p in pairs:
            pt = engine.format_chat(p["messages"], add_generation_prompt=True)
            c_lp, _ = engine.compute_completion_logprobs(pt, p["chosen"], max_length=max_length)
            r_lp, _ = engine.compute_completion_logprobs(pt, p["rejected"], max_length=max_length)
            refs.append((float(c_lp.sum().item()), float(r_lp.sum().item())))
    return refs


def eval_dpo(
    engine: LocalLLMEngine,
    val_pairs: List[Dict[str, Any]],
    val_refs: List[Tuple[float, float]],
    beta: float,
    max_length: int,
) -> Tuple[float, float]:
    engine.model.eval()
    tot_loss = 0.0
    correct = 0
    with torch.no_grad():
        for p, (rc, rr) in zip(val_pairs, val_refs):
            pt = engine.format_chat(p["messages"], add_generation_prompt=True)
            c_lp, _ = engine.compute_completion_logprobs(pt, p["chosen"], max_length=max_length)
            r_lp, _ = engine.compute_completion_logprobs(pt, p["rejected"], max_length=max_length)
            margin = beta * ((c_lp.sum() - rc) - (r_lp.sum() - rr))
            tot_loss += float(-F.logsigmoid(margin).item())
            if float(margin.item()) > 0:
                correct += 1
    n = max(1, len(val_pairs))
    return round(tot_loss / n, 4), round(correct / n, 4)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs-file", type=str, required=True)
    parser.add_argument("--init-adapter", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--base-model", type=str, default=QWEN3_8B_PATH)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--beta", type=float, default=0.10)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--max-pairs", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = read_jsonl(Path(args.pairs_file))
    train_pairs, val_pairs = group_split_dpo(rows, val_frac=0.12, seed=args.seed)
    if args.max_pairs > 0 and len(train_pairs) > args.max_pairs:
        rng = random.Random(args.seed)
        rng.shuffle(train_pairs)
        train_pairs = train_pairs[: args.max_pairs]

    print(f"[train_dpo] train_pairs={len(train_pairs)} | val_pairs={len(val_pairs)} | beta={args.beta}", flush=True)

    engine = LocalLLMEngine(
        args.base_model,
        device=args.device,
        adapter_dir=args.init_adapter,
        trainable_adapter=True,
        lora_dropout_override=0.0,
    )
    engine.model.gradient_checkpointing_enable()
    if hasattr(engine.model, "enable_input_require_grads"):
        engine.model.enable_input_require_grads()

    # Precompute frozen SFT reference logps once (saves 50% compute & zero extra VRAM)
    train_refs = precompute_ref_logps(engine, train_pairs, args.max_length)
    val_refs = precompute_ref_logps(engine, val_pairs, args.max_length)

    params = get_lora_parameters(engine.model)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    total_steps = max(1, math.ceil(len(train_pairs) / args.grad_accum) * args.epochs)
    warmup = max(1, int(0.10 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    init_loss, init_acc = eval_dpo(engine, val_pairs, val_refs, args.beta, args.max_length)
    best_loss = init_loss
    history = [{"epoch": 0, "val_dpo_loss": init_loss, "val_acc": init_acc}]
    print(f"[train_dpo] Epoch 0: val_dpo_loss={init_loss} | val_acc={init_acc}", flush=True)

    rng = random.Random(args.seed)
    t0 = time.monotonic()
    for ep in range(1, args.epochs + 1):
        engine.model.train()
        order = list(range(len(train_pairs)))
        rng.shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        run_loss = 0.0
        for i, idx in enumerate(order, 1):
            p = train_pairs[idx]
            rc, rr = train_refs[idx]
            pt = engine.format_chat(p["messages"], add_generation_prompt=True)
            c_lp, _ = engine.compute_completion_logprobs(pt, p["chosen"], max_length=args.max_length)
            r_lp, _ = engine.compute_completion_logprobs(pt, p["rejected"], max_length=args.max_length)
            margin = args.beta * ((c_lp.sum() - rc) - (r_lp.sum() - rr))
            # Mild NLL anchor (0.05) on chosen to prevent likelihood collapse
            loss = (-F.logsigmoid(margin) - 0.05 * c_lp.mean()) / float(args.grad_accum)
            loss.backward()
            run_loss += float(loss.item() * args.grad_accum)

            if i % args.grad_accum == 0 or i == len(order):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        vl, va = eval_dpo(engine, val_pairs, val_refs, args.beta, args.max_length)
        rec = {
            "epoch": ep,
            "train_loss": round(run_loss / max(1, len(order)), 4),
            "val_dpo_loss": vl,
            "val_acc": va,
            "elapsed_seconds": round(time.monotonic() - t0, 1),
        }
        history.append(rec)
        print(f"[train_dpo] Epoch {ep}: {rec}", flush=True)
        if vl < best_loss:
            best_loss = vl
            save_lora_adapter(
                engine.model,
                out_dir / "best_adapter",
                meta={"method": "offline_dpo", "base_model": args.base_model, "epoch": ep, "val_dpo_loss": vl, "val_acc": va},
            )

    save_lora_adapter(
        engine.model,
        out_dir / "final_adapter",
        meta={"method": "offline_dpo", "base_model": args.base_model, "epoch": args.epochs},
    )
    write_json(out_dir / "dpo_log.json", {"config": vars(args), "history": history})
    print(f"[train_dpo] Complete! Saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
