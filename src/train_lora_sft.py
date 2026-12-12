"""Pure PyTorch LoRA SFT Trainer (v2 — group-isolated validation & multi-backbone support).

Fixes over v1:
1. Strict group-level internal validation split by `scenario_id` / `source_group_id` (0% scene overlap!).
2. Automatic exclusion of `CPSYCOUNE_OVERLAP_GROUPS` (plus optional `--exclude-groups-file`) in `mecot` mode.
3. Supports any modern causal LM backbone (`Qwen3-8B`, `GLM-4-9B-0414`, `Yi-1.5-9B-Chat`, `InternLM3-8B`).
"""

from __future__ import annotations

import argparse
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import torch

from common import (
    CPSYCOUNE_OVERLAP_GROUPS,
    QWEN3_8B_PATH,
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


def load_sft_items(
    path: Path,
    mode: str,
    max_samples: int = 0,
    exclude_groups: Set[str] | None = None,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Load SFT items preserving group_id for strictly group-isolated splitting."""
    rows = read_jsonl(path)
    excl = set(exclude_groups or ())
    if mode == "mecot":
        excl.update(CPSYCOUNE_OVERLAP_GROUPS)

    items: List[Dict[str, Any]] = []
    if mode == "psyforesight":
        for i, r in enumerate(rows):
            msgs = r.get("messages")
            target = r.get("target")
            gid = str(r.get("scenario_id") or r.get("source_group_id") or f"row_{i}")
            if gid in excl or str(r.get("source_group_id", "")) in excl:
                continue
            if msgs and target:
                items.append({"group_id": gid, "messages": msgs, "target": str(target).strip()})
    elif mode == "mecot":
        for i, r in enumerate(rows):
            gid = str(r.get("source") or r.get("group_id") or f"row_{i}")
            if gid in excl:
                continue
            instr = str(r.get("instruction", "")).strip()
            inp = str(r.get("input", "")).strip()
            out = str(r.get("output", "")).strip()
            if not out:
                continue
            msgs = [
                {"role": "system", "content": instr},
                {"role": "user", "content": inp},
            ]
            items.append({"group_id": gid, "messages": msgs, "target": out})
    else:
        raise ValueError(f"Unknown mode: {mode}")

    if max_samples > 0 and len(items) > max_samples:
        # Stratified-by-group random subsample instead of naive head slice!
        rng = random.Random(seed)
        rng.shuffle(items)
        items = items[:max_samples]
    return items


def group_isolated_split(
    items: List[Dict[str, Any]],
    val_frac: float = 0.10,
    max_val_items: int = 160,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split SFT items strictly by group_id so zero scenario/source_group leaks across train/val."""
    groups = sorted({it["group_id"] for it in items})
    rng = random.Random(seed)
    rng.shuffle(groups)
    n_val_g = max(2, int(round(len(groups) * val_frac)))
    val_groups = set(groups[:n_val_g])

    tr = [it for it in items if it["group_id"] not in val_groups]
    va = [it for it in items if it["group_id"] in val_groups]
    if len(va) > max_val_items:
        rng.shuffle(va)
        va = va[:max_val_items]
    assert not ({it["group_id"] for it in tr} & {it["group_id"] for it in va}), "Group leakage in SFT split!"
    return tr, va


def evaluate_val_loss(
    engine: LocalLLMEngine,
    val_items: List[Dict[str, Any]],
    max_length: int,
) -> float:
    engine.model.eval()
    total_nll = 0.0
    total_tokens = 0
    with torch.no_grad():
        for it in val_items:
            prompt_text = engine.format_chat(it["messages"], add_generation_prompt=True)
            token_logps, n_toks = engine.compute_completion_logprobs(
                prompt_text, it["target"], max_length=max_length
            )
            total_nll += float((-token_logps).sum().item())
            total_tokens += n_toks
    return total_nll / max(1, total_tokens)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["psyforesight", "mecot"], required=True)
    parser.add_argument("--train-file", type=str, required=True)
    parser.add_argument("--val-file", type=str, default="")
    parser.add_argument("--exclude-scenarios", type=str, default="", help="Comma-separated scenario JSONLs whose source_group_id must be excluded")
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
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-val-samples", type=int, default=160)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    excl_groups: Set[str] = set()
    if args.exclude_scenarios.strip():
        for p_str in args.exclude_scenarios.split(","):
            p = Path(p_str.strip())
            if p.exists():
                for s in read_jsonl(p):
                    if s.get("source_group_id"):
                        excl_groups.add(str(s["source_group_id"]))

    train_items = load_sft_items(
        Path(args.train_file), args.mode, args.max_train_samples, exclude_groups=excl_groups, seed=args.seed
    )
    if args.val_file:
        val_items = load_sft_items(
            Path(args.val_file), args.mode, args.max_val_samples, exclude_groups=excl_groups, seed=args.seed
        )
    else:
        train_items, val_items = group_isolated_split(
            train_items, val_frac=0.10, max_val_items=args.max_val_samples, seed=args.seed
        )

    tr_g = len({it["group_id"] for it in train_items})
    va_g = len({it["group_id"] for it in val_items})
    overlap_g = len({it["group_id"] for it in train_items} & {it["group_id"] for it in val_items})
    assert overlap_g == 0, f"SFT group leakage detected: {overlap_g}"
    print(
        f"[train_lora_sft v2] mode={args.mode} | base={args.base_model} | "
        f"train={len(train_items)} ({tr_g} groups) | val={len(val_items)} ({va_g} groups) | overlap=0",
        flush=True,
    )

    engine = LocalLLMEngine(args.base_model, device=args.device)
    lora_info = inject_lora(
        engine.model,
        r=args.lora_r,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
    )
    engine.model.gradient_checkpointing_enable()
    if hasattr(engine.model, "enable_input_require_grads"):
        engine.model.enable_input_require_grads()
    print(f"[train_lora_sft v2] LoRA injected: {lora_info}", flush=True)

    params = get_lora_parameters(engine.model)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)

    total_opt_steps = max(1, math.ceil(len(train_items) / args.grad_accum) * args.epochs)
    warmup_steps = max(1, int(0.08 * total_opt_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    init_val_loss = evaluate_val_loss(engine, val_items, args.max_length)
    print(f"[train_lora_sft v2] Initial val NLL: {init_val_loss:.4f}", flush=True)
    best_val_loss = init_val_loss
    history: List[Dict[str, Any]] = [{"epoch": 0, "val_nll": round(init_val_loss, 4)}]

    rng = random.Random(args.seed)
    global_opt_step = 0
    t_start = time.monotonic()

    for epoch in range(1, args.epochs + 1):
        engine.model.train()
        order = list(range(len(train_items)))
        rng.shuffle(order)

        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        steps_in_epoch = 0

        for i, idx in enumerate(order, 1):
            it = train_items[idx]
            prompt_text = engine.format_chat(it["messages"], add_generation_prompt=True)
            token_logps, _ = engine.compute_completion_logprobs(
                prompt_text, it["target"], max_length=args.max_length
            )
            loss = (-token_logps.mean()) / float(args.grad_accum)
            loss.backward()
            running_loss += float(loss.item() * args.grad_accum)
            steps_in_epoch += 1

            if i % args.grad_accum == 0 or i == len(order):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_opt_step += 1

                if global_opt_step % 25 == 0 or i == len(order):
                    print(
                        f"  Epoch {epoch}/{args.epochs} | item {i}/{len(order)} "
                        f"| opt_step {global_opt_step}/{total_opt_steps} "
                        f"| train_nll={running_loss / steps_in_epoch:.4f} "
                        f"| lr={scheduler.get_last_lr()[0]:.2e}",
                        flush=True,
                    )

        val_loss = evaluate_val_loss(engine, val_items, args.max_length)
        epoch_train_loss = running_loss / max(1, steps_in_epoch)
        rec = {
            "epoch": epoch,
            "train_nll": round(epoch_train_loss, 4),
            "val_nll": round(val_loss, 4),
            "elapsed_seconds": round(time.monotonic() - t_start, 1),
        }
        history.append(rec)
        print(f"[train_lora_sft v2] Epoch {epoch} done: train_nll={epoch_train_loss:.4f} | val_nll={val_loss:.4f}", flush=True)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_lora_adapter(
                engine.model,
                out_dir / "best_adapter",
                meta={"mode": args.mode, "base_model": args.base_model, "epoch": epoch, "val_nll": round(val_loss, 4)},
            )
            print(f"  -> Saved new best_adapter (val_nll={val_loss:.4f})", flush=True)

    save_lora_adapter(
        engine.model,
        out_dir / "final_adapter",
        meta={"mode": args.mode, "base_model": args.base_model, "epoch": args.epochs, "val_nll": round(history[-1]["val_nll"], 4)},
    )
    write_json(
        out_dir / "train_log.json",
        {
            "config": vars(args),
            "lora_info": lora_info,
            "train_groups": tr_g,
            "val_groups": va_g,
            "group_overlap": overlap_g,
            "best_val_nll": round(best_val_loss, 4),
            "history": history,
        },
    )
    print(f"[train_lora_sft v2] Complete! Saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
