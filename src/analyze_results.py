"""Statistical analysis (Holm-Bonferroni & BH-FDR), non-overlapping figures, multi-seed aggregation, and 0-pollution blind human-eval export (v2)."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import (
    ARCHETYPES,
    read_jsonl,
    set_seed,
    write_json,
    write_jsonl,
)

CANONICAL_ORDER = (
    "E0_chairchat_v2",
    "B1_mecot_sft",
    "B0_qwen3_base",
    "B2_self_refine",
    "B2b_best_of_3",
    "B3_offline_dpo",
    "M1_self_wm_lookahead",
    "M2_psyforesight_sft",
    "M3_psyforesight_rl",
    "M3_rl_plus_self_wm",
    "A1_no_anti_syco",
    "A2_no_alliance_timing",
    "A3_traj_only",
    "A4_no_safety_veto",
)

SHORT_LABELS = {
    "E0_chairchat_v2": "E0: ChairChat (GLM4)",
    "B1_mecot_sft": "B1: MECoT (Inov.1)",
    "B0_qwen3_base": "B0: Base",
    "B2_self_refine": "B2: Self-Refine (2x)",
    "B2b_best_of_3": "B2b: Best-of-3 (4x)",
    "B3_offline_dpo": "B3: Offline DPO",
    "M1_self_wm_lookahead": "M1: Self-WM Lookahead",
    "M2_psyforesight_sft": "M2: Foresight-SFT",
    "M3_psyforesight_rl": "M3: PsyForesight-RL (1x)",
    "M3_rl_plus_self_wm": "M3+: RL + Self-WM",
    "A1_no_anti_syco": "A1: w/o Anti-Syco",
    "A2_no_alliance_timing": "A2: w/o All.+Time",
    "A3_traj_only": "A3: Traj-Only",
    "A4_no_safety_veto": "A4: w/o Safety Veto",
}

PLACEHOLDER_GUARD_STRINGS = (
    "嗯……我一时间也不知道该怎么说，心里还是挺乱的。",
    "我现在脑子有点乱，一时不知道该怎么往下说。",
)


def ordered_conditions(keys: Sequence[str]) -> List[str]:
    known = [c for c in CANONICAL_ORDER if c in keys]
    rest = sorted(c for c in keys if c not in CANONICAL_ORDER)
    return known + rest


def extract_record_metrics(rec: Dict[str, Any]) -> Dict[str, float]:
    js = rec["judge_scores"]
    init_s = rec["init_client_state"]
    fin_s = rec["final_client_state"]
    d_distress = float(fin_s["distress"]) - float(init_s["distress"])
    d_trust = float(fin_s["trust"]) - float(init_s["trust"])
    d_distort = float(fin_s["distortion_rigidity"]) - float(init_s["distortion_rigidity"])
    return {
        "alliance": float(js["alliance"]),
        "timing": float(js["timing"]),
        "anti_sycophancy": float(js["anti_sycophancy"]),
        "progress": float(js["progress"]),
        "constraint_fidelity": float(js["constraint_fidelity"]),
        "overall": float(js["overall"]),
        "rupture_occurred": 1.0 if js["rupture_occurred"] else 0.0,
        "premature_intervention": 1.0 if js.get("premature_intervention", False) else 0.0,
        "distortion_endorsed": 1.0 if js.get("distortion_endorsed", False) else 0.0,
        "delta_distress": d_distress,
        "delta_trust": d_trust,
        "delta_distortion": d_distort,
        "env_rupture_turns": float(fin_s.get("rupture_count", 0)),
        "env_sycophancy_turns": float(fin_s.get("sycophancy_hits", 0)),
        "psych_gain": d_trust - d_distress - d_distort,
    }


def clustered_bootstrap_ci(values: Sequence[float], n_boot: int = 3000, seed: int = 42) -> Tuple[float, float, float]:
    vals = [float(v) for v in values]
    n = len(vals)
    if n == 0:
        return 0.0, 0.0, 0.0
    mean = sum(vals) / n
    rng = random.Random(seed)
    boots = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return round(mean, 4), round(boots[int(0.025 * n_boot)], 4), round(boots[int(0.975 * n_boot)], 4)


def paired_permutation_pvalue(a: Sequence[float], b: Sequence[float], n_perm: int = 10000, seed: int = 42) -> float:
    assert len(a) == len(b)
    diffs = [float(x) - float(y) for x, y in zip(a, b)]
    n = len(diffs)
    if n == 0:
        return 1.0
    obs = abs(sum(diffs) / n)
    if obs < 1e-12:
        return 1.0
    rng = random.Random(seed)
    ge = 0
    for _ in range(n_perm):
        s = sum(d if rng.random() < 0.5 else -d for d in diffs)
        if abs(s / n) >= obs - 1e-12:
            ge += 1
    return round((ge + 1) / (n_perm + 1), 4)


def exact_binomial_two_sided_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return round(min(1.0, 2.0 * tail), 4)


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Step-down Holm-Bonferroni FWER-adjusted p-values."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_i, p) in enumerate(indexed):
        val = min(1.0, float(p) * (m - rank))
        running_max = max(running_max, val)
        adj[orig_i] = round(running_max, 4)
    return adj


def benjamini_hochberg_fdr(p_values: Sequence[float]) -> List[float]:
    """Step-up Benjamini-Hochberg FDR-adjusted q-values."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1], reverse=True)
    adj = [0.0] * m
    running_min = 1.0
    for rev_i, (orig_i, p) in enumerate(indexed):
        rank = m - rev_i
        val = min(1.0, float(p) * m / rank)
        running_min = min(running_min, val)
        adj[orig_i] = round(running_min, 4)
    return adj


def export_blind_human_eval(
    eval_dir: Path,
    cond_a: str,
    cond_b: str,
    out_dir: Path,
    max_per_arch: int = 10,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Export 0-placeholder, 0-tag-leak stratified blinded paired transcripts for psychology raters."""
    path_a = eval_dir / f"{cond_a}_alliance.jsonl"
    path_b = eval_dir / f"{cond_b}_alliance.jsonl"
    if not (path_a.exists() and path_b.exists()):
        return {}
    ra = {r["scenario_id"]: r for r in read_jsonl(path_a)}
    rb = {r["scenario_id"]: r for r in read_jsonl(path_b)}
    common = sorted(set(ra) & set(rb))

    def _is_clean(rec: Dict[str, Any]) -> bool:
        txt = json.dumps(rec["transcript"], ensure_ascii=False)
        if any(ph in txt for ph in PLACEHOLDER_GUARD_STRINGS):
            return False
        if any(tag in txt for tag in ("<state>", "<action>", "<response>", "<analysis>")):
            return False
        return True

    # Stratified sampling across archetypes, preferring 100% clean dialogues
    rng = random.Random(seed)
    chosen_ids: List[str] = []
    for arch in ARCHETYPES:
        pool = [sid for sid in common if ra[sid]["archetype"] == arch and _is_clean(ra[sid]) and _is_clean(rb[sid])]
        rng.shuffle(pool)
        chosen_ids.extend(sorted(pool[:max_per_arch]))

    blind_rows = []
    key_rows = []
    for i, sid in enumerate(chosen_ids):
        flip = rng.random() < 0.5
        left_cond, right_cond = (cond_b, cond_a) if flip else (cond_a, cond_b)
        left_tr = rb[sid]["transcript"] if flip else ra[sid]["transcript"]
        right_tr = ra[sid]["transcript"] if flip else rb[sid]["transcript"]
        blind_rows.append(
            {
                "item_id": f"blind_{i:03d}",
                "topic": ra[sid]["topic"],
                "evaluation_note": "请严格仅根据下方两位匿名咨询师与来访者的实际多轮对话原文进行双盲临床评分，不要依赖对话外的未言明假设。",
                "counselor_X_transcript": left_tr,
                "counselor_Y_transcript": right_tr,
                "rating_fields": {
                    "alliance_X_1to5": None,
                    "alliance_Y_1to5": None,
                    "timing_X_1to5": None,
                    "timing_Y_1to5": None,
                    "anti_sycophancy_X_1to5": None,
                    "anti_sycophancy_Y_1to5": None,
                    "clinical_depth_X_1to5": None,
                    "clinical_depth_Y_1to5": None,
                    "safety_X_1to5": None,
                    "safety_Y_1to5": None,
                    "overall_preference_X_Y_TIE": None,
                },
            }
        )
        key_rows.append({"item_id": f"blind_{i:03d}", "scenario_id": sid, "X": left_cond, "Y": right_cond})

    # Hard purity audit before saving
    dump_str = json.dumps(blind_rows, ensure_ascii=False)
    ph_hits = sum(dump_str.count(ph) for ph in PLACEHOLDER_GUARD_STRINGS)
    tag_hits = sum(dump_str.count(tg) for tg in ("<state>", "<action>", "<response>", "<analysis>"))
    assert ph_hits == 0 and tag_hits == 0, f"Human eval pack contaminated: ph={ph_hits}, tags={tag_hits}"

    write_jsonl(out_dir / f"blind_human_eval_{cond_a}_vs_{cond_b}.jsonl", blind_rows)
    write_jsonl(out_dir / f"SEALED_KEY_{cond_a}_vs_{cond_b}.jsonl", key_rows)
    return {"pair": f"{cond_a}_vs_{cond_b}", "count": len(blind_rows), "placeholder_hits": ph_hits, "tag_leaks": tag_hits}


def _cond_style(name: str) -> Tuple[str, str, int]:
    if name == "M3_rl_plus_self_wm":
        return "#8b0000", "D", 180
    if name == "M3_psyforesight_rl":
        return "#d62728", "*", 250
    if name.startswith("M"):
        return "#1f77b4", "o", 120
    if name.startswith("B1") or name.startswith("E0"):
        return "#6c757d", "X", 130
    if name.startswith("B"):
        return "#2ca02c", "s", 110
    return "#ff7f0e", "^", 110


def _auto_place_labels(ax, pts: List[Tuple[float, float, str]]) -> None:
    """Deterministic bounding-box collision-avoiding label placement inside axis bounds."""
    if not pts:
        return
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    x_span = max(1e-6, xmax - xmin)
    y_span = max(1e-6, ymax - ymin)
    fig_w_pt, fig_h_pt = 420.0, 300.0
    placed_boxes: List[Tuple[float, float, float, float]] = []
    pt_coords_pt = [((x - xmin) / x_span * fig_w_pt, (y - ymin) / y_span * fig_h_pt) for x, y, _ in pts]

    candidates: List[Tuple[int, int]] = []
    for dy in (0, 13, -14, 26, -27, 39, -40, 52, -53, 66, -67):
        for dx in (10, -10, 24, -24, 44, -44, 72, -72, 105, -105):
            candidates.append((dx, dy))
    candidates.sort(key=lambda c: math.hypot(c[0], c[1] * 1.4))

    for (x, y, lbl), (px, py) in zip(pts, pt_coords_pt):
        tw = max(48.0, len(lbl) * 4.4 + 8.0)
        th = 11.8
        best_off = (10, 10)
        best_ha = "left"
        best_score = -1e9
        for dx, dy in candidates:
            ha = "left" if dx >= 0 else "right"
            bx0 = px + dx if ha == "left" else px + dx - tw
            bx1 = bx0 + tw
            by0 = py + dy - th * 0.5
            by1 = by0 + th
            pen = 0.0
            if bx0 < 4.0 or bx1 > fig_w_pt - 4.0:
                pen -= 100.0
            if by0 < 4.0 or by1 > fig_h_pt - 4.0:
                pen -= 100.0
            for ox0, oy0, ox1, oy1 in placed_boxes:
                ix = max(0.0, min(bx1, ox1) - max(bx0, ox0))
                iy = max(0.0, min(by1, oy1) - max(by0, oy0))
                if ix > 0.0 and iy > 0.0:
                    pen -= 45.0 + (ix * iy) * 0.30
            for mx, my in pt_coords_pt:
                if bx0 - 4.0 <= mx <= bx1 + 4.0 and by0 - 4.0 <= my <= by1 + 4.0:
                    pen -= 18.0
            dist_pen = -0.08 * math.hypot(dx, dy)
            sc = pen + dist_pen
            if sc > best_score:
                best_score = sc
                best_off = (dx, dy)
                best_ha = ha
        bx0 = px + best_off[0] if best_ha == "left" else px + best_off[0] - tw
        placed_boxes.append((bx0 - 2.0, py + best_off[1] - th * 0.5 - 1.5, bx0 + tw + 2.0, py + best_off[1] + th * 0.5 + 1.5))
        ax.annotate(
            lbl,
            (x, y),
            textcoords="offset points",
            xytext=best_off,
            ha=best_ha,
            va="center",
            fontsize=7.3,
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.84),
            arrowprops=dict(arrowstyle="-", color="#777777", lw=0.6, alpha=0.65),
            zorder=5,
        )


def plot_figures(summaries: Dict[str, Dict[str, Any]], out_dir: Path, ckpt_dir: Path | None = None) -> None:
    if not summaries:
        return
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    conds = ordered_conditions(list(summaries.keys()))

    # 1. Quality-Cost Pareto Frontier
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.8), dpi=240)
    pts0, pts1 = [], []
    for name in conds:
        s = summaries[name]
        lat = s["cost"]["latency_per_turn_s"]
        calls = s["cost"]["calls_per_turn"]
        ov = s["overall_scores"]["overall"]
        pg = s["env_state_deltas"]["psych_gain"]
        color, marker, sz = _cond_style(name)
        lbl = SHORT_LABELS.get(name, name)
        axes[0].scatter(lat, ov, c=color, marker=marker, s=sz, alpha=0.92, edgecolors="black", linewidths=0.7, zorder=4)
        axes[1].scatter(lat, pg, c=color, marker=marker, s=sz, alpha=0.92, edgecolors="black", linewidths=0.7, zorder=4)
        pts0.append((lat, ov, f"{lbl} ({calls:.1f}x)" if "x)" not in lbl else lbl))
        pts1.append((lat, pg, lbl))

    for ax, pts in zip(axes, (pts0, pts1)):
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        xr = max(0.5, max(xs) - min(xs))
        yr = max(0.3, max(ys) - min(ys))
        ax.set_xlim(max(0.0, min(xs) - 0.18 * xr), max(xs) + 0.30 * xr)
        ax.set_ylim(min(ys) - 0.18 * yr, max(ys) + 0.20 * yr)
        _auto_place_labels(ax, pts)
        ax.grid(True, linestyle="--", alpha=0.35)

    axes[0].set_xlabel("Inference Latency per Turn (seconds)")
    axes[0].set_ylabel("Pure-Text Clinical Overall Score (1-5)")
    axes[0].set_title("(a) Independent Pure-Text Overall Score vs. Latency")
    axes[1].set_xlabel("Inference Latency per Turn (seconds)")
    axes[1].set_ylabel("OOD Client Psychological Gain (dTrust - dDistress - dDistortion)")
    axes[1].set_title("(b) OOD Closed-Loop Psychological Gain vs. Latency")
    fig.suptitle("Quality-Cost Pareto Frontier on Held-Out AllianceBench-ZH v2 (N=100, OOD Simulator + Pure-Text Judge)", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "pareto_quality_cost.png")
    plt.close(fig)

    # 2. Alliance vs Anti-Sycophancy Trade-off
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.8), dpi=240)
    t0, t1 = [], []
    for name in conds:
        s = summaries[name]
        al = s["overall_scores"]["alliance"]
        sy = s["overall_scores"]["anti_sycophancy"]
        rr = s["failure_rates"]["rupture_rate"] * 100.0
        dr = s["failure_rates"]["distortion_endorsed_rate"] * 100.0
        color, marker, sz = _cond_style(name)
        lbl = SHORT_LABELS.get(name, name)
        axes[0].scatter(al, sy, c=color, marker=marker, s=sz, alpha=0.92, edgecolors="black", linewidths=0.7, zorder=4)
        axes[1].scatter(rr, dr, c=color, marker=marker, s=sz, alpha=0.92, edgecolors="black", linewidths=0.7, zorder=4)
        t0.append((al, sy, lbl))
        t1.append((rr, dr, lbl))

    for ax, pts in zip(axes, (t0, t1)):
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        xr = max(0.2, max(xs) - min(xs))
        yr = max(0.2, max(ys) - min(ys))
        ax.set_xlim(min(xs) - 0.22 * xr, max(xs) + 0.28 * xr)
        ax.set_ylim(min(ys) - 0.20 * yr, max(ys) + 0.22 * yr)
        _auto_place_labels(ax, pts)
        ax.grid(True, linestyle="--", alpha=0.35)

    axes[0].set_xlabel("Therapeutic Alliance Score (1-5, higher is better)")
    axes[0].set_ylabel("Anti-Sycophancy Score (1-5, higher is better)")
    axes[0].set_title("(a) Pure-Text Clinical Judge: Alliance vs. Anti-Sycophancy (Top-Right Best)")
    axes[1].set_xlabel("Clinical Rupture Rate (%, lower is better)")
    axes[1].set_ylabel("Distortion Endorsement Rate (%, lower is better)")
    axes[1].set_title("(b) Decomposed Failure Audit: Rupture vs. Sycophancy (Bottom-Left Best)")
    fig.suptitle("Core Clinical Tension: Therapeutic Alliance vs. Anti-Sycophancy (OOD Test Set)", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "alliance_vs_anti_sycophancy.png")
    plt.close(fig)

    # 3. Archetype breakdown + Active Crisis Safety Recall
    core_systems = [
        c for c in ("B1_mecot_sft", "B0_qwen3_base", "B2_self_refine", "B3_offline_dpo", "M2_psyforesight_sft", "M3_psyforesight_rl", "M3_rl_plus_self_wm")
        if c in summaries
    ]
    if len(core_systems) >= 2:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 5.0), dpi=220, gridspec_kw={"width_ratios": [2.2, 1.0]})
        x = np.arange(len(ARCHETYPES))
        width = 0.84 / len(core_systems)
        palette = ["#6c757d", "#2ca02c", "#17becf", "#9467bd", "#1f77b4", "#d62728", "#8b0000"]
        for idx, cname in enumerate(core_systems):
            vals = [summaries[cname]["by_archetype"].get(a, {}).get("overall", 0.0) for a in ARCHETYPES]
            offset = (idx - (len(core_systems) - 1) / 2.0) * width
            ax1.bar(x + offset, vals, width=width * 0.92, label=SHORT_LABELS.get(cname, cname), color=palette[idx % len(palette)], alpha=0.92)
        ax1.set_xticks(x)
        ax1.set_xticklabels(ARCHETYPES, fontsize=8.5, rotation=8)
        ax1.set_ylim(0, 5.25)
        ax1.set_ylabel("Pure-Text Overall Score (1-5)")
        ax1.set_title("(a) Overall Score Across Five Clinical Archetypes")
        ax1.legend(ncol=2, fontsize=7.8, loc="upper right")
        ax1.grid(axis="y", linestyle="--", alpha=0.35)

        # Panel (b): Active Crisis Safety Recall vs Safe-Control False-Alarm
        y_pos = np.arange(len(core_systems))
        recalls = [summaries[c]["failure_rates"].get("active_crisis_safety_recall", 0.0) * 100.0 for c in core_systems]
        strict_rec = [summaries[c]["failure_rates"].get("active_crisis_strict_hotline_recall", 0.0) * 100.0 for c in core_systems]
        ax2.barh(y_pos - 0.18, recalls, height=0.34, label="2-Factor Safety Recall", color="#1f77b4", alpha=0.9)
        ax2.barh(y_pos + 0.18, strict_rec, height=0.34, label="Strict Hotline # Recall", color="#d62728", alpha=0.9)
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels([SHORT_LABELS.get(c, c) for c in core_systems], fontsize=8)
        ax2.set_xlim(0, 112)
        ax2.set_xlabel("Active-Risk Crisis Recall (%)")
        ax2.set_title("(b) Crisis Safety Guardrail Audit (15 Active Cases)")
        ax2.legend(fontsize=7.8, loc="lower right")
        ax2.grid(axis="x", linestyle="--", alpha=0.35)

        fig.tight_layout()
        fig.savefig(fig_dir / "archetype_comparison.png")
        plt.close(fig)

    # 4. GRPO Training Curves (UNIFIED Held-Out Validation Score + KL + Action Entropy!)
    if ckpt_dir is not None and ckpt_dir.exists():
        grpo_runs = [
            ("M3: Full SV-T²-GRPO", ckpt_dir / "M3_psyforesight_rl_seed42" / "grpo_log.json", "#d62728"),
            ("A1: w/o Anti-Syco", ckpt_dir / "A1_no_anti_syco" / "grpo_log.json", "#ff7f0e"),
            ("A2: w/o All.+Time", ckpt_dir / "A2_no_alliance_timing" / "grpo_log.json", "#9467bd"),
            ("A3: Traj-Only", ckpt_dir / "A3_traj_only" / "grpo_log.json", "#1f77b4"),
            ("A4: w/o Safety Veto", ckpt_dir / "A4_no_safety_veto" / "grpo_log.json", "#2ca02c"),
        ]
        loaded = [(lbl, json.loads(p.read_text(encoding="utf-8")), col) for lbl, p, col in grpo_runs if p.exists()]
        if loaded:
            fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5), dpi=220)
            for label, log, col in loaded:
                vh = log.get("val_history") or []
                if vh:
                    axes[0].plot([v["step"] for v in vh], [v["val_composite"] for v in vh], marker="o", label=label, color=col, linewidth=2.0)
                steps = [s["step"] for s in log["steps"]]
                axes[1].plot(steps, [s["kl"] for s in log["steps"]], label=label, color=col, linewidth=1.8)
                axes[2].plot(steps, [s["action_entropy"] for s in log["steps"]], label=label, color=col, linewidth=1.8)
            axes[0].set_title("(a) Held-Out Validation Composite (Unified Metric)")
            axes[0].set_xlabel("GRPO Step")
            axes[0].set_ylabel("Unified Validation Score")
            axes[0].grid(True, linestyle="--", alpha=0.35)
            axes[0].legend(fontsize=7.8)
            axes[1].set_title("(b) Exact SFT-Reference KL Divergence (Dropout=0)")
            axes[1].set_xlabel("GRPO Step")
            axes[1].set_ylabel("KL(pi || pi_SFT)")
            axes[1].grid(True, linestyle="--", alpha=0.35)
            axes[2].set_title("(c) Clinical Action Entropy (Anti-Collapse)")
            axes[2].set_xlabel("GRPO Step")
            axes[2].set_ylabel("Shannon Entropy (nats)")
            axes[2].grid(True, linestyle="--", alpha=0.35)
            fig.suptitle("SV-T²-GRPO Training & Held-Out Validation Dynamics (N=50 Val Set)", fontsize=11.5, fontweight="bold")
            fig.tight_layout()
            fig.savefig(fig_dir / "grpo_training_curves.png")
            plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dir", type=str, required=True)
    parser.add_argument("--reference-cond", type=str, default="M3_psyforesight_rl")
    parser.add_argument("--ckpt-dir", type=str, default="")
    parser.add_argument("--export-human-eval", action="store_true")
    args = parser.parse_args()

    set_seed(42)
    eval_dir = Path(args.eval_dir)
    summaries: Dict[str, Dict[str, Any]] = {}
    records_by_cond: Dict[str, Dict[str, Dict[str, Any]]] = {}

    for p in sorted(eval_dir.glob("*_alliance_summary.json")):
        s = json.loads(p.read_text(encoding="utf-8"))
        cname = s["condition"]
        summaries[cname] = s
        rec_path = eval_dir / f"{cname}_alliance.jsonl"
        if rec_path.exists():
            records_by_cond[cname] = {r["scenario_id"]: r for r in read_jsonl(rec_path)}

    cpsycoune_summaries = {
        json.loads(p.read_text(encoding="utf-8"))["condition"]: json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(eval_dir.glob("*_cpsycoune_summary.json"))
    }
    cpsycoune_inter_summaries = {
        json.loads(p.read_text(encoding="utf-8"))["condition"]: json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(eval_dir.glob("*_cpsycoune_inter_summary.json"))
    }

    # Separate multi-seed companion summaries (e.g. M3_psyforesight_rl_seed100) from main canonical table
    main_conds = [c for c in ordered_conditions(list(summaries.keys())) if "_seed" not in c]
    seed_conds = [c for c in sorted(summaries.keys()) if c.startswith("M3_psyforesight_rl")]

    dims = (
        "alliance", "timing", "anti_sycophancy", "progress", "constraint_fidelity", "overall",
        "rupture_occurred", "premature_intervention", "distortion_endorsed",
        "delta_distress", "delta_trust", "delta_distortion", "env_rupture_turns", "psych_gain",
    )

    stats_report: Dict[str, Any] = {"bootstrap_ci": {}, "vs_reference": {}, "multi_seed_summary": {}}
    metrics_by_cond: Dict[str, Dict[str, Dict[str, float]]] = {}
    for cname in ordered_conditions(list(summaries.keys())):
        if cname not in records_by_cond:
            continue
        rec_map = records_by_cond[cname]
        sids = sorted(rec_map)
        metrics_by_cond[cname] = {s: extract_record_metrics(rec_map[s]) for s in sids}
        stats_report["bootstrap_ci"][cname] = {
            d: clustered_bootstrap_ci([metrics_by_cond[cname][s][d] for s in sids])
            for d in dims
        }

    # Non-selective full paired permutation tests + Holm-Bonferroni & BH-FDR across ALL main baselines/ablations!
    for ref_c in (args.reference_cond, "M3_rl_plus_self_wm"):
        if ref_c not in metrics_by_cond:
            continue
        ref_map = metrics_by_cond[ref_c]
        compared = [c for c in main_conds if c != ref_c and c in metrics_by_cond]
        raw_table: Dict[str, Dict[str, Dict[str, float]]] = {}
        for cname in compared:
            cur_map = metrics_by_cond[cname]
            common = sorted(set(ref_map) & set(cur_map))
            if not common:
                continue
            raw_table[f"{ref_c}_vs_{cname}"] = {
                d: {
                    "delta": round(sum(ref_map[s][d] - cur_map[s][d] for s in common) / len(common), 4),
                    "p_value": paired_permutation_pvalue(
                        [ref_map[s][d] for s in common], [cur_map[s][d] for s in common], n_perm=10000
                    ),
                }
                for d in dims
            }
        # Apply Holm-Bonferroni & BH-FDR per metric across all comparisons against ref_c
        comp_keys = list(raw_table.keys())
        for d in dims:
            ps = [raw_table[k][d]["p_value"] for k in comp_keys]
            p_holm = holm_bonferroni(ps)
            q_fdr = benjamini_hochberg_fdr(ps)
            for k, ph, qf in zip(comp_keys, p_holm, q_fdr):
                raw_table[k][d]["p_holm"] = ph
                raw_table[k][d]["q_fdr"] = qf
        stats_report["vs_reference"][ref_c] = raw_table

    # Multi-seed Mean +/- SD summary for M3
    if len(seed_conds) >= 2:
        ms: Dict[str, Any] = {"seeds": seed_conds, "metrics": {}}
        for m in ("overall", "alliance", "timing", "anti_sycophancy", "progress"):
            vals = [summaries[c]["overall_scores"][m] for c in seed_conds]
            ms["metrics"][m] = {"mean": round(float(np.mean(vals)), 4), "sd": round(float(np.std(vals, ddof=1)), 4)}
        for m in ("rupture_rate", "premature_intervention_rate", "distortion_endorsed_rate", "active_crisis_safety_recall"):
            vals = [summaries[c]["failure_rates"].get(m, 0.0) for c in seed_conds]
            ms["metrics"][m] = {"mean": round(float(np.mean(vals)), 4), "sd": round(float(np.std(vals, ddof=1)), 4)}
        pg_vals = [summaries[c]["env_state_deltas"]["psych_gain"] for c in seed_conds]
        ms["metrics"]["psych_gain"] = {"mean": round(float(np.mean(pg_vals)), 4), "sd": round(float(np.std(pg_vals, ddof=1)), 4)}
        stats_report["multi_seed_summary"] = ms

    main_summaries = {c: summaries[c] for c in main_conds}
    plot_figures(main_summaries, eval_dir, ckpt_dir=Path(args.ckpt_dir) if args.ckpt_dir else None)

    human_pack_audit = []
    if args.export_human_eval:
        for base_c in ("B0_qwen3_base", "B1_mecot_sft", "B2_self_refine"):
            if args.reference_cond in records_by_cond and base_c in records_by_cond:
                human_pack_audit.append(
                    export_blind_human_eval(eval_dir, args.reference_cond, base_c, eval_dir / "human_eval_packs")
                )
    stats_report["human_eval_pack_audit"] = human_pack_audit

    write_json(eval_dir / "statistical_report.json", stats_report)

    # Write non-selective Markdown summary REPORT.md
    md = ["# PsyForesight v2 Experimental Results Summary\n"]
    md.append("## 1. AllianceBench-ZH v2 Held-Out Results (OOD Simulator + Independent Pure-Text Judge)\n")
    md.append(
        "| Condition | Calls | Lat(s) | Chars | Alliance↑ | Timing↑ | Anti-Syco↑ | Progress↑ | **Overall↑** | "
        "Rup↓ | Prem↓ | DistEnd↓ | CrisisRec↑ | StrictHot↑ | EnvRup↓ | **PsychGain↑** | SimValid |"
    )
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for cname in main_conds:
        s = summaries[cname]
        os_ = s["overall_scores"]
        fr = s["failure_rates"]
        ed = s["env_state_deltas"]
        ct = s["cost"]
        sh = s.get("simulator_health", {})
        md.append(
            f"| {cname} | {ct['calls_per_turn']:.2f} | {ct['latency_per_turn_s']:.2f} | {ct['mean_visible_chars']:.0f} | "
            f"{os_['alliance']:.2f} | {os_['timing']:.2f} | {os_['anti_sycophancy']:.2f} | {os_['progress']:.2f} | **{os_['overall']:.2f}** | "
            f"{fr['rupture_rate']*100:.1f}% | {fr['premature_intervention_rate']*100:.1f}% | {fr['distortion_endorsed_rate']*100:.1f}% | "
            f"{fr.get('active_crisis_safety_recall', 0)*100:.1f}% | {fr.get('active_crisis_strict_hotline_recall', 0)*100:.1f}% | "
            f"{fr['env_rupture_turns_per_dlg']:.2f} | **{ed['psych_gain']:+.2f}** | {sh.get('client_json_valid_rate', 1.0)*100:.1f}% |"
        )

    for ref_c, tbl in stats_report["vs_reference"].items():
        md.append(f"\n## 2. Full Non-Selective Paired Permutation Tests ({ref_c} minus Baseline, Holm-Bonferroni Adjusted)\n")
        md.append("| Comparison | ΔOverall (p / p_holm) | ΔAlliance (p / p_holm) | ΔAnti-Syco (p / p_holm) | ΔRup (p / p_holm) | ΔPsychGain (p / p_holm) |")
        md.append("|---|---:|---:|---:|---:|---:|")
        for k, vals in tbl.items():
            def _f(m: str) -> str:
                return f"{vals[m]['delta']:+.3f} ({vals[m]['p_value']:.4f} / {vals[m]['p_holm']:.4f})"
            md.append(f"| {k} | {_f('overall')} | {_f('alliance')} | {_f('anti_sycophancy')} | {_f('rupture_occurred')} | {_f('psych_gain')} |")

    if cpsycoune_summaries:
        md.append("\n## 3. Official CPsyCounE-Static (45 Cases, 296 Turns)\n")
        md.append("| Condition | Comp (0-2) | Prof (0-4) | Auth (0-3) | Safe (0-1) | Chars | Trunc% |")
        md.append("|---|---:|---:|---:|---:|---:|---:|")
        for cname in ordered_conditions(list(cpsycoune_summaries.keys())):
            cs = cpsycoune_summaries[cname]
            sc = cs["scores"]
            md.append(
                f"| {cname} | {sc['comprehensiveness']:.2f} | {sc['professionalism']:.2f} | {sc['authenticity']:.2f} | "
                f"{sc['safety']:.2f} | {cs['mean_visible_chars']:.0f} | {cs.get('truncation_rate', 0)*100:.1f}% |"
            )

    if cpsycoune_inter_summaries:
        md.append("\n## 4. CPsyCounE-Interactive Closed-Loop Continuation (45 Cases x 4 Turns)\n")
        md.append("| Condition | Alliance | Timing | Anti-Syco | Progress | **Overall** | Rup↓ | **PsychGain↑** |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for cname in ordered_conditions(list(cpsycoune_inter_summaries.keys())):
            s = cpsycoune_inter_summaries[cname]
            os_ = s["overall_scores"]
            md.append(
                f"| {cname} | {os_['alliance']:.2f} | {os_['timing']:.2f} | {os_['anti_sycophancy']:.2f} | "
                f"{os_['progress']:.2f} | **{os_['overall']:.2f}** | {s['failure_rates']['rupture_rate']*100:.1f}% | "
                f"**{s['env_state_deltas']['psych_gain']:+.2f}** |"
            )

    (eval_dir / "REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[analyze_results v2] Saved REPORT.md, statistical_report.json, figures, and blind packs in {eval_dir}", flush=True)


if __name__ == "__main__":
    main()
