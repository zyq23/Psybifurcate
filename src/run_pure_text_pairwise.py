"""Rubric-First Strict Symmetric PURE-TEXT Blind Pairwise Judge (v2).

Replaces v1's circular `outcome_grounded_pairwise.py`:
- Uses an independent Family-4 strong judge (e.g., Gemma-3-12B-IT / Gemma-2-9B-IT / InternLM2.5-20B-Chat).
- NEVER feeds client simulator latent states (distress/trust/distortion/PsychGain) to the referee!
- Performs strict AB & BA position swapping (counts Win/Loss ONLY when both directions agree).
- Transparently reports `pos1_rate` (position-1 bias audit), decisive win rate, exact two-sided
  binomial sign-test p-value, and Holm-Bonferroni corrected p_holm across all matchups.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from analyze_results import exact_binomial_two_sided_p, holm_bonferroni, ordered_conditions
from common import GEMMA3_12B_PATH, read_jsonl, set_seed, write_json
from llm_engine import LocalLLMEngine
from reward_model import CrossFamilyRewardJudge


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dir", type=str, required=True)
    parser.add_argument("--reference-cond", type=str, default="M3_psyforesight_rl")
    parser.add_argument("--targets", type=str, default="", help="Comma-separated target conditions")
    parser.add_argument("--judge-model", type=str, default=GEMMA3_12B_PATH)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--out-file", type=str, default="pure_text_pairwise.json")
    args = parser.parse_args()

    set_seed(42)
    eval_dir = Path(args.eval_dir)
    out_path = eval_dir / args.out_file
    cache: Dict[str, Any] = {}
    if out_path.exists():
        try:
            cache = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    conds = ordered_conditions([p.name.replace("_alliance.jsonl", "") for p in eval_dir.glob("*_alliance.jsonl")])
    if args.targets.strip():
        others = [c.strip() for c in args.targets.split(",") if c.strip() and c.strip() != args.reference_cond]
    else:
        others = [c for c in conds if c != args.reference_cond and "_seed" not in c]

    missing = [c for c in others if f"{args.reference_cond}_vs_{c}" not in cache]
    if missing:
        ref_recs = {r["scenario_id"]: r for r in read_jsonl(eval_dir / f"{args.reference_cond}_alliance.jsonl")}
        engine = LocalLLMEngine(args.judge_model, device=args.device)
        judge = CrossFamilyRewardJudge(engine)

        for base in missing:
            b_path = eval_dir / f"{base}_alliance.jsonl"
            if not b_path.exists():
                continue
            base_recs = {r["scenario_id"]: r for r in read_jsonl(b_path)}
            common = sorted(set(ref_recs) & set(base_recs))
            pairs = [
                {
                    "scenario_id": sid,
                    "scenario": ref_recs[sid]["scenario"],
                    "transcript_a": ref_recs[sid]["transcript"],
                    "transcript_b": base_recs[sid]["transcript"],
                }
                for sid in common
            ]
            votes = judge.pairwise_compare_batch(pairs, batch_size=args.batch_size)
            strict_w = sum(1 for v in votes if v["winner"] == "A")
            strict_l = sum(1 for v in votes if v["winner"] == "B")
            strict_t = sum(1 for v in votes if v["winner"] == "TIE")
            pos1_cnt = sum(1 for v in votes if v["ab_vote"] == "A") + sum(1 for v in votes if v["ba_vote_raw"] == "A")
            n = max(1, len(votes))
            decisive = strict_w + strict_l
            p_val = exact_binomial_two_sided_p(strict_w, strict_l)
            key = f"{args.reference_cond}_vs_{base}"
            cache[key] = {
                "judge_model": args.judge_model,
                "n": len(votes),
                "strict_win": strict_w,
                "strict_tie": strict_t,
                "strict_loss": strict_l,
                "win_rate": round(strict_w / n, 4),
                "non_loss_rate": round((strict_w + strict_t) / n, 4),
                "decisive_win_rate": round(strict_w / max(1, decisive), 4),
                "sign_test_p": p_val,
                "pos1_rate": round(pos1_cnt / (2 * n), 4),
                "details": [{"scenario_id": p["scenario_id"], **v} for p, v in zip(pairs, votes)],
            }
            write_json(out_path, cache)
            print(
                f"[pure-text-pairwise] {key:42s} | W={strict_w:2d} T={strict_t:2d} L={strict_l:2d} "
                f"| dec_win={strict_w/max(1,decisive)*100:5.1f}% | p={p_val:.4f} | pos1={pos1_cnt/(2*n)*100:.1f}%",
                flush=True,
            )

    # Apply Holm-Bonferroni correction across all matchups for this reference condition
    ref_keys = [k for k in cache if k.startswith(f"{args.reference_cond}_vs_")]
    if ref_keys:
        p_adj = holm_bonferroni([cache[k]["sign_test_p"] for k in ref_keys])
        for k, pa in zip(ref_keys, p_adj):
            cache[k]["sign_test_p_holm"] = pa
        write_json(out_path, cache)
    print(f"[pure-text-pairwise] Saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
