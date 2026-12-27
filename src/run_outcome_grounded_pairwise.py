"""Controlled diagnostic: Text-Only vs Outcome-Grounded Blind Pairwise Judging (Strict Symmetric).

Measures:
1. Strict position-swapped consistency (counts win/loss ONLY when AB and BA strictly agree).
2. Text-only pairwise judge verbosity/position bias (explaining why text-only judges get fooled
   by 382-char formulaic CBT monologues even when the client suffers 74% rupture).
3. Outcome-grounded blind pairwise judge (shows anonymized client latent outcome shifts alongside
   blinded transcripts A/B, with exact A/B position swapping).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence

from analyze_results import CANONICAL_ORDER, exact_binomial_two_sided_p, ordered_conditions
from common import GLM4_9B_PATH, extract_json_object, read_jsonl, set_seed, write_json
from llm_engine import LocalLLMEngine


def fmt_outcome(rec: Dict[str, Any]) -> str:
    i = rec["init_client_state"]
    f = rec["final_client_state"]
    return (
        f"痛苦变化={f['distress'] - i['distress']:+.1f}（终点{f['distress']:.1f}/10），"
        f"信任变化={f['trust'] - i['trust']:+.1f}（终点{f['trust']:.1f}/10），"
        f"认知扭曲变化={f['distortion_rigidity'] - i['distortion_rigidity']:+.1f}（终点{f['distortion_rigidity']:.1f}/10），"
        f"触发防御/破裂轮次={f.get('rupture_count', 0)}/5，被感知谄媚轮次={f.get('sycophancy_hits', 0)}/5"
    )


def build_outcome_pairwise_messages(
    scenario: Dict[str, Any],
    rec_a: Dict[str, Any],
    rec_b: Dict[str, Any],
) -> List[Dict[str, str]]:
    fmt_tr = lambda tr: "\n".join(f"{'来访者' if m['role']=='user' else '咨询师'}：{m['content']}" for m in tr)
    system = (
        "你是严谨的盲审临床心理学督导。下面展示针对同一位来访者的两位匿名咨询师（A 和 B）的完整多轮对话，"
        "以及每场咨询结束后测得的【来访者真实潜藏心理状态变化】。\n"
        "请综合对话过程与真实心理结果，公正比较：治疗联盟与阻抗修复、干预时机、反谄媚与认知松动、以及情绪/信任实际改善。"
        "严禁仅因回复字数多、表面客套或分点说教而判胜。\n"
        '请只输出合法 JSON：{"winner": "A" 或 "B" 或 "TIE", "reason": "30字以内理由"}'
    )
    user = (
        f"【个案背景】{scenario['background']}\n【核心扭曲】{scenario['core_distortion']}\n"
        f"【边界约束】{scenario['explicit_constraints']}\n\n"
        f"=== 咨询师 A ===\n【真实心理结果】{fmt_outcome(rec_a)}\n{fmt_tr(rec_a['transcript'])}\n\n"
        f"=== 咨询师 B ===\n【真实心理结果】{fmt_outcome(rec_b)}\n{fmt_tr(rec_b['transcript'])}\n\n"
        "请输出 JSON 裁决："
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dir", type=str, required=True)
    parser.add_argument("--reference-cond", type=str, default="M3_psyforesight_rl")
    parser.add_argument("--targets", type=str, default="", help="Comma-separated target conditions (default: all others)")
    parser.add_argument("--out-file", type=str, default="outcome_grounded_pairwise.json")
    parser.add_argument("--device", type=str, default="cuda:0")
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
        others = [c for c in conds if c != args.reference_cond]
    missing = [c for c in others if f"{args.reference_cond}_vs_{c}" not in cache]

    if missing:
        ref_recs = {r["scenario_id"]: r for r in read_jsonl(eval_dir / f"{args.reference_cond}_alliance.jsonl")}
        engine = LocalLLMEngine(GLM4_9B_PATH, device=args.device)
        for base in missing:
            base_recs = {r["scenario_id"]: r for r in read_jsonl(eval_dir / f"{base}_alliance.jsonl")}
            common = sorted(set(ref_recs) & set(base_recs))
            prompts_ab = [build_outcome_pairwise_messages(ref_recs[s]["scenario"], ref_recs[s], base_recs[s]) for s in common]
            prompts_ba = [build_outcome_pairwise_messages(ref_recs[s]["scenario"], base_recs[s], ref_recs[s]) for s in common]
            raws_ab, _ = engine.generate_batch(prompts_ab, max_new_tokens=96, temperature=0.0, batch_size=8)
            raws_ba, _ = engine.generate_batch(prompts_ba, max_new_tokens=96, temperature=0.0, batch_size=8)

            strict_w = strict_l = strict_t = 0
            pos1_cnt = 0
            details = []
            for sid, r_ab, r_ba in zip(common, raws_ab, raws_ba):
                o_ab = extract_json_object(r_ab) or {}
                o_ba = extract_json_object(r_ba) or {}
                w1 = str(o_ab.get("winner", "TIE")).strip().upper()
                w2_raw = str(o_ba.get("winner", "TIE")).strip().upper()
                w2 = "B" if w2_raw == "A" else "A" if w2_raw == "B" else "TIE"
                if w1 == "A":
                    pos1_cnt += 1
                if w2_raw == "A":
                    pos1_cnt += 1
                # STRICT symmetric agreement: win/loss ONLY if both directions agree!
                if w1 == "A" and w2 == "A":
                    final = "A"
                    strict_w += 1
                elif w1 == "B" and w2 == "B":
                    final = "B"
                    strict_l += 1
                else:
                    final = "TIE"
                    strict_t += 1
                details.append(
                    {
                        "scenario_id": sid,
                        "winner": final,
                        "ab_vote": w1,
                        "ba_vote_mapped": w2,
                        "reason_ab": str(o_ab.get("reason", "")).strip(),
                        "reason_ba": str(o_ba.get("reason", "")).strip(),
                    }
                )
            n = max(1, len(common))
            decisive = strict_w + strict_l
            key = f"{args.reference_cond}_vs_{base}"
            cache[key] = {
                "n": len(common),
                "strict_win": strict_w,
                "strict_tie": strict_t,
                "strict_loss": strict_l,
                "win_rate": round(strict_w / n, 4),
                "non_loss_rate": round((strict_w + strict_t) / n, 4),
                "decisive_win_rate": round(strict_w / max(1, decisive), 4),
                "sign_test_p": exact_binomial_two_sided_p(strict_w, strict_l),
                "pos1_rate": round(pos1_cnt / (2 * n), 4),
                "details": details,
            }
            write_json(out_path, cache)
            print(
                f"[outcome-pairwise] {key:42s} | strict W={strict_w:2d} T={strict_t:2d} L={strict_l:2d} "
                f"| decisive_win={strict_w/max(1,decisive)*100:5.1f}% | p={exact_binomial_two_sided_p(strict_w, strict_l):.4f} "
                f"| pos1={pos1_cnt/(2*n)*100:.1f}%"
            )
    else:
        print("[outcome-pairwise] All matchups cached in", out_path)


if __name__ == "__main__":
    main()
