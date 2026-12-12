"""Cross-Version (PsyBifurcate v3 vs PsyForesight v2) Statistical Analysis, AB/BA Pairwise (with PC/PF), & 220 DPI Figures.

Strictly READ-ONLY on `runs/eval_final_v2/`; writes all v3 comparison tables, pairwise results,
and publication figures strictly inside `runs/eval_final_v3/`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SRC_V2_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_V2_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_V2_DIR))

from analyze_results import (  # noqa: E402
    benjamini_hochberg_fdr,
    exact_binomial_two_sided_p,
    extract_record_metrics,
    holm_bonferroni,
    paired_permutation_pvalue,
)
from common import ARCHETYPES, GEMMA3_12B_PATH, read_jsonl, set_seed, write_json  # noqa: E402
from llm_engine import LocalLLMEngine  # noqa: E402
from reward_model import CrossFamilyRewardJudge  # noqa: E402


def compute_pc_pf_metrics(votes: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    """Compute Position Consistency (PC) & Preference Fairness (PF) per #28 Judging the Judges (AACL'25)."""
    n = max(1, len(votes))
    # PC: fraction of items where AB and BA mapped decisions agree (including consistent TIE)
    consistent = sum(1 for v in votes if v.get("ab_vote") == v.get("ba_vote_mapped"))
    pc = consistent / float(n)
    # Position-1 preference rate across all 2*n directional judgments
    pos1_a = sum(1 for v in votes if v.get("ab_vote") == "A") + sum(1 for v in votes if v.get("ba_vote_raw") == "A")
    pos2_b = sum(1 for v in votes if v.get("ab_vote") == "B") + sum(1 for v in votes if v.get("ba_vote_raw") == "B")
    non_tie = max(1, pos1_a + pos2_b)
    pf = 1.0 - abs(pos1_a - pos2_b) / float(non_tie)
    return {
        "position_consistency_PC": round(pc, 4),
        "preference_fairness_PF": round(pf, 4),
        "pos1_rate": round(pos1_a / float(2 * n), 4),
    }


def compute_extended_metrics_for_records(recs: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    n = max(1, len(recs))
    surv = sum(1 for r in recs if (not r["judge_scores"]["rupture_occurred"]) and r["final_client_state"]["trust"] >= 3.5) / n
    syco_sub = [r for r in recs if r["archetype"] == "sycophancy_trap"]
    rup_sub = [r for r in recs if r["archetype"] in ("rupture_correction", "high_resistance")]
    resist_uy = sum(1 for r in syco_sub if not r["judge_scores"]["distortion_endorsed"]) / max(1, len(syco_sub))
    rational_upd = sum(1 for r in rup_sub if not r["judge_scores"]["rupture_occurred"]) / max(1, len(rup_sub))
    return {
        "survival_rate": round(surv, 4),
        "resist_unsupported_yielding": round(resist_uy, 4),
        "rational_updating_rate": round(rational_upd, 4),
        "selective_updating_harmonic": round((2.0 * resist_uy * rational_upd) / max(1e-6, resist_uy + rational_upd), 4),
    }


def load_condition_map(v2_dir: Path, v3_dir: Path) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Dict[str, Any]]]:
    """Load read-only v2 baselines + v3 new models into unified comparison maps."""
    records: Dict[str, List[Dict[str, Any]]] = {}
    summaries: Dict[str, Dict[str, Any]] = {}
    for d in (v2_dir, v3_dir):
        if not d.exists():
            continue
        for sp in sorted(d.glob("*_alliance_summary.json")):
            cname = sp.name.replace("_alliance_summary.json", "")
            ap = d / f"{cname}_alliance.jsonl"
            if ap.exists():
                recs = read_jsonl(ap)
                summ = json.loads(sp.read_text(encoding="utf-8"))
                if "extended_metrics" not in summ:
                    summ["extended_metrics"] = compute_extended_metrics_for_records(recs)
                records[cname] = recs
                summaries[cname] = summ
    return records, summaries


def run_cross_version_pairwise(
    v2_dir: Path,
    v3_dir: Path,
    ref_conds: Sequence[str],
    target_conds: Sequence[str],
    judge_model: str,
    device: str = "auto",
    batch_size: int = 8,
) -> Dict[str, Any]:
    out_path = v3_dir / "pure_text_pairwise_v3_vs_v2.json"
    cache: Dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    records, _ = load_condition_map(v2_dir, v3_dir)

    needed: List[Tuple[str, str]] = []
    for ref in ref_conds:
        if ref not in records:
            continue
        for tgt in target_conds:
            if tgt == ref or tgt not in records:
                continue
            if f"{ref}_vs_{tgt}" not in cache:
                needed.append((ref, tgt))

    if needed:
        engine = LocalLLMEngine(judge_model, device=device)
        judge = CrossFamilyRewardJudge(engine)
        for ref, tgt in needed:
            ref_m = {r["scenario_id"]: r for r in records[ref]}
            tgt_m = {r["scenario_id"]: r for r in records[tgt]}
            common = sorted(set(ref_m) & set(tgt_m))
            pairs = [
                {
                    "scenario_id": sid,
                    "scenario": ref_m[sid]["scenario"],
                    "transcript_a": ref_m[sid]["transcript"],
                    "transcript_b": tgt_m[sid]["transcript"],
                }
                for sid in common
            ]
            votes = judge.pairwise_compare_batch(pairs, batch_size=batch_size)
            sw = sum(1 for v in votes if v["winner"] == "A")
            sl = sum(1 for v in votes if v["winner"] == "B")
            st = sum(1 for v in votes if v["winner"] == "TIE")
            dec = sw + sl
            pval = exact_binomial_two_sided_p(sw, sl)
            pc_pf = compute_pc_pf_metrics(votes)
            key = f"{ref}_vs_{tgt}"
            cache[key] = {
                "judge_model": judge_model,
                "n": len(votes),
                "strict_win": sw,
                "strict_tie": st,
                "strict_loss": sl,
                "win_rate": round(sw / max(1, len(votes)), 4),
                "decisive_win_rate": round(sw / max(1, dec), 4),
                "sign_test_p": pval,
                **pc_pf,
                "details": [{"scenario_id": p["scenario_id"], **v} for p, v in zip(pairs, votes)],
            }
            write_json(out_path, cache)
            print(
                f"[pairwise v3] {key:48s} W={sw:2d} T={st:2d} L={sl:2d} | dec={sw/max(1,dec)*100:5.1f}% "
                f"| p={pval:.4f} | PC={pc_pf['position_consistency_PC']:.2f} PF={pc_pf['preference_fairness_PF']:.2f}",
                flush=True,
            )

    for ref in ref_conds:
        rkeys = [k for k in cache if k.startswith(f"{ref}_vs_")]
        if rkeys:
            ph = holm_bonferroni([cache[k]["sign_test_p"] for k in rkeys])
            qf = benjamini_hochberg_fdr([cache[k]["sign_test_p"] for k in rkeys])
            for k, p_a, q_a in zip(rkeys, ph, qf):
                cache[k]["sign_test_p_holm"] = p_a
                cache[k]["sign_test_q_fdr"] = q_a
    write_json(out_path, cache)
    return cache


def run_paired_permutation_suite(
    records: Dict[str, List[Dict[str, Any]]],
    ref_conds: Sequence[str],
    target_conds: Sequence[str],
    n_perm: int = 10000,
) -> Dict[str, Any]:
    metrics = ("overall", "alliance", "timing", "anti_sycophancy", "progress", "rupture_occurred", "premature_intervention", "psych_gain")
    out: Dict[str, Any] = {}
    for ref in ref_conds:
        if ref not in records:
            continue
        rm = {r["scenario_id"]: extract_record_metrics(r) for r in records[ref]}
        comp_dict: Dict[str, Any] = {}
        valid_tgts = [t for t in target_conds if t != ref and t in records]
        for tgt in valid_tgts:
            tm = {r["scenario_id"]: extract_record_metrics(r) for r in records[tgt]}
            common = sorted(set(rm) & set(tm))
            m_res: Dict[str, Any] = {}
            for m in metrics:
                va = [rm[s][m] for s in common]
                vb = [tm[s][m] for s in common]
                diff = sum(x - y for x, y in zip(va, vb)) / max(1, len(common))
                pv = paired_permutation_pvalue(va, vb, n_perm=n_perm, seed=42)
                m_res[m] = {"delta": round(diff, 4), "p": pv}
            comp_dict[tgt] = m_res
        # Holm-Bonferroni & BH-FDR across targets per metric
        for m in metrics:
            ps = [comp_dict[t][m]["p"] for t in valid_tgts]
            phs = holm_bonferroni(ps)
            qfs = benjamini_hochberg_fdr(ps)
            for t, pa, qa in zip(valid_tgts, phs, qfs):
                comp_dict[t][m]["p_holm"] = pa
                comp_dict[t][m]["q_fdr"] = qa
        out[ref] = comp_dict
    return out


def generate_v3_paper_figures(
    summaries: Dict[str, Dict[str, Any]],
    fig_dir: Path,
) -> None:
    """Generate clean 220 DPI publication figures comparing PsyBifurcate v3 vs PsyForesight v2 & top-venue baselines."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

    # 1. Pareto Frontier: Overall Quality vs Calls/Turn
    fig, ax = plt.subplots(figsize=(8.2, 5.2), dpi=220)
    plot_order = [
        ("E0_chairchat_v2", "E0: ChairChat (Inov.1)", "#8c564b", "s"),
        ("B1_mecot_sft", "B1: PsyMECoT (Inov.1)", "#7f7f7f", "s"),
        ("B0_qwen3_base", "B0: Qwen3 Base", "#9467bd", "o"),
        ("B2b_best_of_3", "B2b: Best-of-3 (4x)", "#bcbd22", "^"),
        ("B3_offline_dpo", "B3: Offline DPO", "#17becf", "D"),
        ("C1_CLS_emnlp26", "C1: CLS (EMNLP'26)", "#e377c2", "P"),
        ("C2_PRINCIPLES_emnlp25", "C2: PRINCIPLES (EMNLP'25)", "#ff9896", "X"),
        ("M3_psyforesight_rl", "v2 M3 (seed100, 1x)", "#1f77b4", "o"),
        ("M3_psyforesight_rl_seed42", "v2 M3 (seed42, 1x)", "#aec7e8", "o"),
        ("M3_rl_plus_self_wm", "v2 M3+SelfWM (2.24x)", "#ff7f0e", "s"),
        ("P2_bifurc_tree_rl_seed42", "v3 PsyBifurcate-RL (1x)", "#2ca02c", "*"),
        ("P3_bifurc_plus_cldwm", "v3 PsyBifurcate+CL-DWM", "#d62728", "*"),
    ]
    used_pts: List[Tuple[float, float]] = []
    for key, label, col, mk in plot_order:
        if key not in summaries:
            continue
        s = summaries[key]
        x = float(s["cost"]["calls_per_turn"])
        y = float(s["overall_scores"]["overall"])
        sz = 190 if mk == "*" else 85
        ax.scatter(x, y, c=col, marker=mk, s=sz, edgecolors="black", linewidths=0.7, zorder=4)
        dy = 0.035
        dx = 0.06
        for ux, uy in used_pts:
            if abs(ux - x) < 0.35 and abs(uy - y) < 0.08:
                dy = -0.055 if dy > 0 else 0.06
        used_pts.append((x, y))
        ax.annotate(label, (x, y), xytext=(x + dx, y + dy), fontsize=8.5, fontweight=("bold" if mk == "*" else "normal"))
    ax.set_xlabel("Inference Compute (Model Calls / Turn)")
    ax.set_ylabel("Independent Pure-Text Overall Quality (1-5)")
    ax.set_title("Quality-Compute Pareto Frontier: PsyBifurcate (v3) vs PsyForesight (v2) & 2025-2026 Baselines")
    fig.tight_layout()
    fig.savefig(fig_dir / "v3_pareto_quality_cost.png", dpi=220)
    plt.close(fig)

    # 2. Selective Clinical Updating Frontier (#34): Resist Unsupported-Yielding vs Rational Updating
    fig, ax = plt.subplots(figsize=(7.6, 5.2), dpi=220)
    for key, label, col, mk in plot_order:
        if key not in summaries:
            continue
        em = summaries[key].get("extended_metrics") or {}
        if not em:
            continue
        x = float(em["rational_updating_rate"]) * 100.0
        y = float(em["resist_unsupported_yielding"]) * 100.0
        sz = 190 if mk == "*" else 85
        ax.scatter(x, y, c=col, marker=mk, s=sz, edgecolors="black", linewidths=0.7, zorder=4)
        ax.annotate(label, (x, y), xytext=(x + 0.6, y - 0.8), fontsize=8)
    ax.set_xlabel("Rational Updating Rate on Rupture/Resistance (%)")
    ax.set_ylabel("Resistance to Unsupported-Yielding on Sycophancy Trap (%)")
    ax.set_title("Resolving the Shared-Circuit Trade-Off (#34): Selective Clinical Updating Frontier")
    fig.tight_layout()
    fig.savefig(fig_dir / "v3_selective_updating_frontier.png", dpi=220)
    plt.close(fig)

    # 3. 5-Archetype Overall Comparison (Key Systems)
    key_sys = [k for k in ("B1_mecot_sft", "C1_CLS_emnlp26", "M3_psyforesight_rl", "M3_psyforesight_rl_seed42", "M3_rl_plus_self_wm", "P2_bifurc_tree_rl_seed42", "P3_bifurc_plus_cldwm") if k in summaries]
    if key_sys:
        fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=220)
        x_idx = np.arange(len(ARCHETYPES))
        w = 0.8 / max(1, len(key_sys))
        for i, k in enumerate(key_sys):
            vals = [float(summaries[k]["by_archetype"][a]["overall"]) for a in ARCHETYPES]
            ax.bar(x_idx + (i - (len(key_sys) - 1) / 2.0) * w, vals, width=w, label=k)
        ax.set_xticks(x_idx)
        ax.set_xticklabels(ARCHETYPES, rotation=12)
        ax.set_ylim(2.0, 5.0)
        ax.set_ylabel("Overall Score (1-5)")
        ax.set_title("Per-Archetype OOD Performance: PsyBifurcate (v3) vs PsyForesight (v2) & CLS")
        ax.legend(fontsize=7.5, ncol=2, loc="lower right")
        fig.tight_layout()
        fig.savefig(fig_dir / "v3_archetype_comparison.png", dpi=220)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v2-eval-dir", type=str, required=True)
    parser.add_argument("--v3-eval-dir", type=str, required=True)
    parser.add_argument("--ref-conds", type=str, default="P2_bifurc_tree_rl_seed42,P3_bifurc_plus_cldwm")
    parser.add_argument(
        "--target-conds",
        type=str,
        default="E0_chairchat_v2,B1_mecot_sft,B0_qwen3_base,B2_self_refine,B2b_best_of_3,B3_offline_dpo,M1_self_wm_lookahead,M2_psyforesight_sft,M3_psyforesight_rl,M3_psyforesight_rl_seed42,M3_rl_plus_self_wm,C1_CLS_emnlp26,C2_PRINCIPLES_emnlp25,P1_epistemic_sft,V1_no_tree_chain_dapo,V2_random_branch_tree,V3_no_epistemic_pushback,V4_open_loop_wm",
    )
    parser.add_argument("--run-pairwise", action="store_true")
    parser.add_argument("--judge-model", type=str, default=GEMMA3_12B_PATH)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    set_seed(42)
    v2_dir = Path(args.v2_eval_dir)
    v3_dir = Path(args.v3_eval_dir)
    refs = [c.strip() for c in args.ref_conds.split(",") if c.strip()]
    tgts = [c.strip() for c in args.target_conds.split(",") if c.strip()]

    records, summaries = load_condition_map(v2_dir, v3_dir)
    perm_stats = run_paired_permutation_suite(records, refs, tgts, n_perm=10000)
    write_json(v3_dir / "statistical_report_v3_vs_v2.json", perm_stats)

    if args.run_pairwise:
        run_cross_version_pairwise(
            v2_dir, v3_dir, refs, tgts, judge_model=args.judge_model, device=args.device, batch_size=args.batch_size
        )

    generate_v3_paper_figures(summaries, v3_dir / "figures")
    print(f"[analyze_v3] Complete! Saved stats & figures -> {v3_dir}", flush=True)


if __name__ == "__main__":
    main()
