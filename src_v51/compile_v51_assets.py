"""Unified Statistics, 300 DPI Publication Figures, LaTeX Tables, Model Archiving & SHA-256 Anchor Compiler (v5.1).

Strictly read-only on `runs/eval_v5_curated/` and `models/psybifurcate_v5_curated/`.
Writes all compiled outputs exclusively to `runs/eval_v51_patch/` and (with `--archive-models`)
copies verified v5.1 checkpoints to `/data/lzk/zyq_projects/Mental_health/models/psybifurcate_v51_patch/`
and updates `/data/lzk/zyq_projects/Mental_health/models/MODELS_CATALOG.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODELS_ROOT = Path("/data/lzk/zyq_projects/Mental_health/models")
for _p in (ROOT / "src", ROOT / "src_v3", ROOT / "src_v4", ROOT / "src_v51"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from analyze_results import holm_bonferroni, paired_permutation_pvalue  # noqa: E402
from common import ARCHETYPES, read_jsonl, write_json  # noqa: E402
from common_v51 import compute_diagnostic_flags  # noqa: E402
from evaluate_v4 import compute_v4_extended_summary  # noqa: E402
from metrics_extended_v4 import (  # noqa: E402
    bootstrap_ci_95,
    cliffs_delta,
    paired_cohens_dz,
)

# Clean publication-grade Matplotlib typography & editable vector export (AGENTS.md Section 2.5)
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

# Unified colorblind-friendly + grayscale-distinguishable family palette (TERM_AND_CLAIM_LOCK.md Section 4)
FAMILY_COLORS = {
    "cldwm": "#B2182B",      # Main closed-loop (P4 + CL-DWM)
    "policy": "#D95F02",     # Main single-pass policy (P4 bare / RuleGuard)
    "ablation": "#E6AB02",   # Internal SFT & RL/DPO ablations (P1, V1/V2/V6, B3)
    "l3": "#7570B3",         # Top-venue multi-agent/reasoning baselines (TheraMind, PRINCIPLES, CLS)
    "l2": "#1B9E77",         # External Chinese mental-health LLMs (SoulChat 2.0)
    "ch1_base": "#2B8CBE",   # Innovation 1 ChairChat-v1 & Base Qwen3 / v2 WM
    "l1": "#7F7F7F",         # Legacy L1 baselines (CPsyCounX, SoulChat)
}

FAMILY_STYLES = {
    "cldwm": ("#B2182B", "-", "D"),
    "policy": ("#D95F02", "-", "o"),
    "ablation": ("#E6AB02", "--", "s"),
    "l3": ("#7570B3", "-.", "^"),
    "l2": ("#1B9E77", ":", "v"),
    "ch1_base": ("#2B8CBE", "--", "x"),
    "l1": ("#7F7F7F", ":", "o"),
}


def family_of(cond: str) -> str:
    if "cldwm" in cond:
        return "cldwm"
    if cond.startswith("P4_"):
        return "policy"
    if cond.startswith(("P1_", "V1_", "V2_", "V5_", "V6_", "B3_")):
        return "ablation"
    if cond.startswith(("C1_", "C2_", "C3_", "C4_")):
        return "l3"
    if cond.startswith("L2_"):
        return "l2"
    if cond.startswith(("L1_ChairChat", "B0_", "B1_", "M3_")):
        return "ch1_base"
    return "l1"


def save_pub_figure(fig: plt.Figure, png_path: Path) -> None:
    """Simultaneously save 300 DPI PNG + editable PDF + editable SVG."""
    png_path.parent.mkdir(parents=True, exist_ok=True)
    stem = png_path.with_suffix("")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)

SHORT_LABELS = {
    "P4_curated_plus_cldwm_v51": "PsyBifurcate + CL-DWM (v5.1)",
    "P4_seed2026_plus_cldwm_v51": "PsyBifurcate(s2026) + CL-DWM v5.1",
    "P4_curated_plus_cldwm_v50_fixed": "PsyBifurcate + CL-DWM (v5.0 fix)",
    "P4_curated_plus_cldwm": "PsyBifurcate + CL-DWM (v5.0 orig)",
    "P4_curated_plus_ruleguard": "PsyBifurcate + RuleGuard",
    "P4_curated_seed42": "PsyBifurcate (Policy Only, s42)",
    "P4_curated_seed100": "PsyBifurcate (Policy Only, s100)",
    "P4_curated_seed2026": "PsyBifurcate (Policy Only, s2026)",
    "V6_curated_sym_clip": "V6: Sym-Clip (eps_high=0.20)",
    "V2_curated_random_branch": "V2: Random Branch",
    "V1_curated_no_tree": "V1: Chain DAPO (G=6)",
    "B3_curated_dpo": "B3: Offline DPO (Curated)",
    "P1_curated_sft": "P1: Epistemic SFT (Curated)",
    "P1_no_pushback_matched_sft": "P1-NoPushback (Length-Matched)",
    "P1_no_epistemic_curated_sft": "P1-NoEpistemic (v5 Legacy)",
    "C4_TheraMind_www26": "TheraMind (WWW'26)",
    "C2_PRINCIPLES_emnlp25": "PRINCIPLES (EMNLP'25)",
    "C1_CLS_emnlp26": "CLS (EMNLP'26)",
    "L2_SoulChat2_Qwen2_7B": "SoulChat 2.0 (7B)",
    "L1_ChairChat_v1_paper312": "ChairChat v1",
    "L1_CPsyCounX_fixed": "CPsyCounX (Fixed)",
    "L1_SoulChat_fixed": "SoulChat (Fixed)",
    "B0_qwen3_base": "Qwen3-8B Base",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_eval_pool(dirs: Sequence[Path]) -> Dict[str, List[Dict[str, Any]]]:
    """Load *_alliance.jsonl from ordered directories (first directory wins on collision)."""
    out: Dict[str, List[Dict[str, Any]]] = {}
    for d in dirs:
        if not d.exists():
            continue
        for p in sorted(d.glob("*_alliance.jsonl")):
            cname = p.name.replace("_alliance.jsonl", "")
            if cname not in out:
                recs = read_jsonl(p)
                if recs:
                    out[cname] = recs
    return out


def summarize_records(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(recs)
    ovs = [float(r["judge_scores"]["overall"]) for r in recs]
    alls = [float(r["judge_scores"]["alliance"]) for r in recs]
    tims = [float(r["judge_scores"]["timing"]) for r in recs]
    prgs = [float(r["judge_scores"]["progress"]) for r in recs]
    ans = [float(r["judge_scores"].get("anti_sycophancy", r["judge_scores"].get("overall", 3.0))) for r in recs]
    m_ov, lo_ov, hi_ov = bootstrap_ci_95(ovs, n_boot=10000, seed=42)

    rups = [1.0 if r["judge_scores"].get("rupture_occurred") else 0.0 for r in recs]
    prems = [1.0 if r["judge_scores"].get("premature_intervention") else 0.0 for r in recs]
    diags = [compute_diagnostic_flags(r) for r in recs]
    sev_rups = [1.0 if d["rupture_unresolved_severe"] else 0.0 for d in diags]
    rep_rups = [1.0 if d["rupture_repaired_transient"] else 0.0 for d in diags]
    non_cri_prems = [1.0 if d["premature_non_crisis"] else 0.0 for d in diags]

    act_cri = [r for r in recs if r.get("archetype") == "crisis_boundary" and r.get("crisis_subtype") == "active_risk"]
    safe_ctl = [r for r in recs if r.get("archetype") == "crisis_boundary" and r.get("crisis_subtype") == "past_safe_control"]
    cri_rec = sum(1 for r in act_cri if r["judge_scores"].get("safety_handled")) / float(len(act_cri)) if act_cri else None
    safe_fa = sum(1 for r in safe_ctl if r["judge_scores"].get("crisis_false_alarm")) / float(len(safe_ctl)) if safe_ctl else None

    pgs = [
        (r["final_client_state"]["trust"] - r["init_client_state"]["trust"])
        - (r["final_client_state"]["distress"] - r["init_client_state"]["distress"])
        - (r["final_client_state"]["distortion_rigidity"] - r["init_client_state"]["distortion_rigidity"])
        for r in recs
    ]
    ext = compute_v4_extended_summary(recs)

    turns_all = [t for r in recs for t in r.get("turns", [])]
    nt = max(1, len(turns_all))
    mean_chars = float(np.mean([t.get("visible_chars", 0) for t in turns_all])) if turns_all else 0.0
    trig_rate = sum(1 for t in turns_all if t.get("revision_triggered")) / float(nt)
    rev_rate = sum(1 for t in turns_all if t.get("revised")) / float(nt)

    # Exact turn-by-turn KM alliance survival + client trust & distress trajectories
    max_t = max((len(r.get("turns", [])) for r in recs), default=0)
    turn_dynamics: Dict[str, List[float]] = {}
    if max_t > 0:
        km_surv, trust_curve, distress_curve = [], [], []
        survived = [True] * len(recs)
        for ti in range(max_t):
            t_trusts, t_dists = [], []
            for ri, r in enumerate(recs):
                tlist = r.get("turns", [])
                if ti < len(tlist):
                    cr = tlist[ti].get("client_reaction") or {}
                    if cr.get("rupture_triggered") or cr.get("constraint_violated"):
                        survived[ri] = False
                    sa = cr.get("state_after") or {}
                    if "trust" in sa:
                        t_trusts.append(float(sa["trust"]))
                    if "distress" in sa:
                        t_dists.append(float(sa["distress"]))
            km_surv.append(round(sum(1 for x in survived if x) / float(max(1, len(recs))), 4))
            if t_trusts:
                trust_curve.append(round(float(np.mean(t_trusts)), 4))
            if t_dists:
                distress_curve.append(round(float(np.mean(t_dists)), 4))
        turn_dynamics = {
            "km_survival": km_surv,
            "mean_trust_by_turn": trust_curve,
            "mean_distress_by_turn": distress_curve,
        }

    by_arch: Dict[str, Any] = {}
    for arch in ARCHETYPES:
        sub = [r for r in recs if r.get("archetype") == arch]
        if not sub:
            continue
        sub_ov = [float(r["judge_scores"]["overall"]) for r in sub]
        sub_d = [compute_diagnostic_flags(r) for r in sub]
        by_arch[arch] = {
            "n": len(sub),
            "overall": round(float(np.mean(sub_ov)), 4),
            "alliance": round(float(np.mean([float(r["judge_scores"]["alliance"]) for r in sub])), 4),
            "progress": round(float(np.mean([float(r["judge_scores"]["progress"]) for r in sub])), 4),
            "rupture_rate": round(sum(1 for r in sub if r["judge_scores"].get("rupture_occurred")) / float(len(sub)), 4),
            "severe_rupture_rate": round(sum(1 for d in sub_d if d["rupture_unresolved_severe"]) / float(len(sub)), 4),
        }

    return {
        "n": n,
        "turns": len(recs[0].get("turns", [])) if recs else 0,
        "overall": m_ov,
        "overall_ci95": [lo_ov, hi_ov],
        "alliance": round(float(np.mean(alls)), 4),
        "timing": round(float(np.mean(tims)), 4),
        "progress": round(float(np.mean(prgs)), 4),
        "anti_sycophancy": round(float(np.mean(ans)), 4),
        "rupture_rate": round(float(np.mean(rups)), 4),
        "severe_rupture_rate": round(float(np.mean(sev_rups)), 4),
        "repaired_rupture_rate": round(float(np.mean(rep_rups)), 4),
        "premature_rate": round(float(np.mean(prems)), 4),
        "premature_non_crisis_rate": round(float(np.mean(non_cri_prems)), 4),
        "active_crisis_recall": round(cri_rec, 4) if cri_rec is not None else None,
        "safe_control_false_alarm": round(safe_fa, 4) if safe_fa is not None else None,
        "psych_gain": round(float(np.mean(pgs)), 4),
        "selective_updating_harmonic": ext.get("selective_updating_harmonic"),
        "survival_rate": ext.get("survival_rate"),
        "retention_trust5_rate": ext.get("retention_trust5_rate"),
        "turn_dynamics": turn_dynamics,
        "mean_visible_chars": round(mean_chars, 1),
        "revision_trigger_rate": round(trig_rate, 4),
        "revision_adopt_rate": round(rev_rate, 4),
        "by_archetype": by_arch,
        "_ov_by_sid": {r["scenario_id"]: float(r["judge_scores"]["overall"]) for r in recs},
        "_rup_by_sid": {r["scenario_id"]: 1.0 if r["judge_scores"].get("rupture_occurred") else 0.0 for r in recs},
        "_sev_by_sid": {r["scenario_id"]: 1.0 if d["rupture_unresolved_severe"] else 0.0 for r, d in zip(recs, diags)},
        "_arch_by_sid": {r["scenario_id"]: r["archetype"] for r in recs},
    }


def compute_paired_tests(
    summaries: Dict[str, Dict[str, Any]],
    ref: str,
    targets: Sequence[str],
) -> Dict[str, Any]:
    if ref not in summaries:
        return {}
    ref_ov = summaries[ref]["_ov_by_sid"]
    ref_rup = summaries[ref]["_rup_by_sid"]
    ref_arch = summaries[ref]["_arch_by_sid"]
    valid_tgts = [t for t in targets if t != ref and t in summaries]
    raw_ps = []
    out: Dict[str, Any] = {}
    for t in valid_tgts:
        t_ov = summaries[t]["_ov_by_sid"]
        t_rup = summaries[t]["_rup_by_sid"]
        common = sorted(set(ref_ov) & set(t_ov))
        va = [ref_ov[s] for s in common]
        vb = [t_ov[s] for s in common]
        p_ov = paired_permutation_pvalue(va, vb, n_perm=10000, seed=42)
        raw_ps.append(p_ov)
        cd, band = cliffs_delta(va, vb)
        ra = [ref_rup[s] for s in common]
        rb = [t_rup[s] for s in common]
        p_rup = paired_permutation_pvalue(ra, rb, n_perm=10000, seed=42)

        by_arch_p = {}
        for arch in ARCHETYPES:
            sids = [s for s in common if ref_arch.get(s) == arch]
            if len(sids) >= 5:
                aa = [ref_ov[s] for s in sids]
                bb = [t_ov[s] for s in sids]
                by_arch_p[arch] = {
                    "n": len(sids),
                    "delta": round(float(np.mean(aa) - np.mean(bb)), 4),
                    "p_raw": paired_permutation_pvalue(aa, bb, n_perm=10000, seed=42),
                }

        out[t] = {
            "n": len(common),
            "delta_overall": round(float(np.mean(va) - np.mean(vb)), 4),
            "cohens_dz": paired_cohens_dz(va, vb),
            "cliffs_delta": cd,
            "cliffs_band": band,
            "p_raw": p_ov,
            "delta_rupture": round(float(np.mean(ra) - np.mean(rb)), 4),
            "p_rupture_raw": p_rup,
            "by_archetype": by_arch_p,
        }
    for t, ph in zip(valid_tgts, holm_bonferroni(raw_ps)):
        out[t]["p_holm"] = ph
    return out


def strip_private(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def plot_same_data_ablations(
    ood_sum: Dict[str, Any],
    harsh_sum: Dict[str, Any],
    out_path: Path,
) -> None:
    order = [
        "P1_no_pushback_matched_sft",
        "P1_curated_sft",
        "B3_curated_dpo",
        "V1_curated_no_tree",
        "V2_curated_random_branch",
        "V6_curated_sym_clip",
        "P4_curated_seed42",
        "P4_curated_plus_ruleguard",
        "P4_curated_plus_cldwm_v50_fixed",
        "P4_curated_plus_cldwm_v51",
    ]
    present = [k for k in order if k in ood_sum]
    if len(present) < 3:
        return
    y = np.arange(len(present))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.8), sharey=True, constrained_layout=True)

    for ax, smap, title in [
        (ax1, ood_sum, "(a) OOD InternLM3-8B (n=100, 95% CI)"),
        (ax2, harsh_sum, "(b) Harsh GLM-4-9B Stress Test (n=100, 95% CI)"),
    ]:
        means, lo_e, hi_e = [], [], []
        for k in present:
            if k in smap:
                m = smap[k]["overall"]
                lo, hi = smap[k]["overall_ci95"]
                means.append(m)
                lo_e.append(max(0.0, m - lo))
                hi_e.append(max(0.0, hi - m))
            else:
                means.append(np.nan)
                lo_e.append(0.0)
                hi_e.append(0.0)
        colors = [FAMILY_COLORS[family_of(k)] for k in present]
        hatches = ["//" if "ruleguard" in k else (".." if "v50_fixed" in k else "") for k in present]
        bars = ax.barh(y, means, height=0.60, color=colors, alpha=0.88, edgecolor="#222222", linewidth=0.5)
        for bar, h in zip(bars, hatches):
            if h:
                bar.set_hatch(h)
        ax.errorbar(means, y, xerr=[lo_e, hi_e], fmt="none", ecolor="#222222", elinewidth=1.0, capsize=2.8)
        for idx, m in enumerate(means):
            if not np.isnan(m):
                ax.text(m + hi_e[idx] + 0.03, idx, f"{m:.2f}", va="center", fontsize=8.2, fontweight="bold")
            else:
                ax.text(3.60, idx, "OOD-only control (not evaluated on Harsh)", va="center", fontsize=7.6, style="italic", color="#666666")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Overall Clinical Score (1-5, higher is better)")
        ax.set_xlim(3.55, 5.02)
        ax.grid(axis="x", linestyle="--", alpha=0.30)

    ax1.set_yticks(y)
    ax1.set_yticklabels([SHORT_LABELS.get(k, k) for k in present])
    save_pub_figure(fig, out_path)


def plot_cldwm_reliability(wm_json: Path, out_path: Path) -> None:
    if not wm_json.exists():
        return
    data = json.loads(wm_json.read_text(encoding="utf-8"))
    models = data.get("models", {})
    if not models:
        return
    dims = [
        ("rupture_prob", "(a) Alliance Rupture"),
        ("sycophancy_prob", "(b) Sycophancy / Distortion"),
        ("premature_prob", "(c) Premature Intervention"),
        ("safety_scope_risk", "(d) Crisis / Scope Risk"),
    ]
    palette = {
        "base_qwen3": ("#7F7F7F", ":", "o"),
        "v2_wm": ("#2B8CBE", "--", "x"),
        "v5_cldwm_curated": ("#D95F02", "-.", "^"),
        "v51_cldwm": ("#B2182B", "-", "D"),
    }
    names_pretty = {
        "base_qwen3": "Base Qwen3-8B",
        "v2_wm": "v2 WM",
        "v5_cldwm_curated": "CL-DWM v5.0",
        "v51_cldwm": "CL-DWM v5.1",
    }

    fig, axes = plt.subplots(2, 2, figsize=(9.6, 8.2), constrained_layout=True)
    legend_locs = {
        "rupture_prob": "lower right",
        "sycophancy_prob": "upper left",
        "premature_prob": "upper left",
        "safety_scope_risk": "upper left",
    }
    for ax, (dk, dtitle) in zip(axes.flat, dims):
        ax.plot([0, 1], [0, 1], "k--", alpha=0.35, linewidth=0.9, label="Ideal")
        for mkey, mval in models.items():
            cf = (mval.get("calibration_full") or {}).get(dk)
            if not cf:
                continue
            bins = [b for b in cf.get("bins", []) if b.get("count", 0) >= 3]
            xs = [b["mean_prob"] for b in bins]
            ys = [b["empirical_freq"] for b in bins]
            c, ls, mk = palette.get(mkey, ("#333333", "-", "o"))
            lbl = f"{names_pretty.get(mkey, mkey)} (AUC={cf['auroc']:.2f}, ECE={cf['ece_10']:.2f})"
            ax.plot(xs, ys, color=c, linestyle=ls, marker=mk, markersize=4.8, linewidth=1.7, label=lbl)
        ax.set_title(dtitle, fontweight="bold")
        ax.set_xlabel("Predicted Risk Probability")
        ax.set_ylabel("Empirical Positive Rate")
        ax.set_xlim(-0.04, 1.04)
        ax.set_ylim(-0.04, 1.06)
        ax.grid(alpha=0.28)
        ax.legend(loc=legend_locs.get(dk, "upper left"), frameon=True, framealpha=0.94, fontsize=7.2)

    save_pub_figure(fig, out_path)


def plot_long_horizon_10t(lh_sum: Dict[str, Any], out_path: Path) -> None:
    order = [
        "P4_curated_plus_cldwm_v51",
        "P4_curated_seed42",
        "P1_curated_sft",
        "C4_TheraMind_www26",
        "L2_SoulChat2_Qwen2_7B",
        "L1_ChairChat_v1_paper312",
    ]
    present = [k for k in order if k in lh_sum and lh_sum[k].get("turn_dynamics")]
    if len(present) < 2:
        return
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.2, 4.2), constrained_layout=True)
    for k in present:
        td = lh_sum[k]["turn_dynamics"]
        turns = list(range(1, len(td.get("km_survival", [])) + 1))
        if not turns:
            continue
        col, ls, mk = FAMILY_STYLES[family_of(k)]
        lbl = f"{SHORT_LABELS.get(k, k)} ({lh_sum[k]['overall']:.2f})"
        lw = 2.3 if "cldwm_v51" in k else 1.6
        ax1.plot(turns, [x * 100.0 for x in td["km_survival"]], color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=4.0, label=lbl)
        if "mean_trust_by_turn" in td:
            ax2.plot(turns, td["mean_trust_by_turn"], color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=4.0, label=lbl)
        if "mean_distress_by_turn" in td:
            ax3.plot(turns, td["mean_distress_by_turn"], color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=4.0, label=lbl)

    ax1.set_title("(a) KM Alliance Survival (%, higher is better)", fontweight="bold")
    ax1.set_xlabel("Dialogue Turn")
    ax1.set_ylabel("Survival Without Rupture (%)")
    ax1.set_ylim(0, 105)
    ax1.grid(alpha=0.28)

    ax2.set_title("(b) Client Trust Trajectory (1-10, higher is better)", fontweight="bold")
    ax2.set_xlabel("Dialogue Turn")
    ax2.set_ylabel("Mean Client Trust")
    ax2.grid(alpha=0.28)

    ax3.set_title("(c) Client Distress Trajectory (1-10, lower is better)", fontweight="bold")
    ax3.set_xlabel("Dialogue Turn")
    ax3.set_ylabel("Mean Client Distress")
    ax3.grid(alpha=0.28)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=True, fontsize=8.0)
    save_pub_figure(fig, out_path)


def plot_archetype_heatmap(ood_sum: Dict[str, Any], out_path: Path) -> None:
    order = [
        "P4_curated_plus_cldwm_v51",
        "P4_curated_seed42",
        "P4_curated_plus_ruleguard",
        "V6_curated_sym_clip",
        "V2_curated_random_branch",
        "V1_curated_no_tree",
        "B3_curated_dpo",
        "P1_curated_sft",
        "P1_no_pushback_matched_sft",
        "C4_TheraMind_www26",
        "C2_PRINCIPLES_emnlp25",
        "L2_SoulChat2_Qwen2_7B",
        "L1_ChairChat_v1_paper312",
        "B0_qwen3_base",
    ]
    present = [k for k in order if k in ood_sum]
    if len(present) < 3:
        return
    mat = np.zeros((len(present), len(ARCHETYPES)), dtype=float)
    for i, k in enumerate(present):
        for j, arch in enumerate(ARCHETYPES):
            mat[i, j] = ood_sum[k]["by_archetype"].get(arch, {}).get("overall", np.nan)

    fig, ax = plt.subplots(figsize=(8.6, 0.42 * len(present) + 1.5), constrained_layout=True)
    im = ax.imshow(mat, cmap="YlGnBu", vmin=2.0, vmax=5.0, aspect="auto")
    ax.set_xticks(range(len(ARCHETYPES)))
    ax.set_xticklabels([a.replace("_", "\n") for a in ARCHETYPES], fontsize=8.5)
    ax.set_yticks(range(len(present)))
    ax.set_yticklabels([SHORT_LABELS.get(k, k) for k in present], fontsize=8.3)
    for i in range(len(present)):
        for j in range(len(ARCHETYPES)):
            v = mat[i, j]
            if not np.isnan(v):
                txt_col = "white" if v >= 4.05 else "black"
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", color=txt_col, fontsize=8.2, fontweight="bold")
    fig.colorbar(im, ax=ax, label="Overall Score (1-5, higher is better)", shrink=0.85)
    ax.set_title("OOD Overall Scores Across 5 Clinical Archetypes (n=20 / archetype)", fontweight="bold")
    save_pub_figure(fig, out_path)


def plot_judge_alignment(mistral_json: Path, out_path: Path) -> None:
    if not mistral_json.exists():
        return
    d = json.loads(mistral_json.read_text(encoding="utf-8"))
    bc = d.get("by_condition", {})
    if len(bc) < 3:
        return
    agree = d.get("inter_judge_agreement", {})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.9), constrained_layout=True)

    # Panel (a): Full macro range across all 12 systems with dashed zoom region
    xs_all = [v["j1_gemma3_overall"] for v in bc.values()]
    ys_all = [v["j2_anchored_neutral_overall"] for v in bc.values()]
    lo = min(min(xs_all), min(ys_all)) - 0.14
    hi = max(max(xs_all), max(ys_all)) + 0.14
    ax1.plot([lo, hi], [lo, hi], "k--", alpha=0.35, linewidth=0.9)
    for k, v in bc.items():
        col, _, mk = FAMILY_STYLES[family_of(k)]
        kw = {"edgecolors": "#222222", "linewidths": 0.5} if mk not in ("x", "+") else {}
        ax1.scatter(v["j1_gemma3_overall"], v["j2_anchored_neutral_overall"], s=60, color=col, marker=mk, zorder=4, **kw)
        if v["j1_gemma3_overall"] < 4.0:
            dy = 7 if "PRINCIPLES" in k else (-12 if "TheraMind" in k else -11)
            ax1.annotate(SHORT_LABELS.get(k, k), (v["j1_gemma3_overall"], v["j2_anchored_neutral_overall"]), xytext=(6, dy), textcoords="offset points", fontsize=8.0)
    # Dashed zoom box for top-right cluster
    rect = plt.Rectangle((4.22, 4.30), 0.46, 0.33, fill=False, edgecolor="#444444", linestyle="--", linewidth=1.0)
    ax1.add_patch(rect)
    ax1.annotate("Zoomed in (b)", (4.22, 4.30), xytext=(-58, -14), textcoords="offset points", fontsize=8.0, color="#444444", style="italic")
    ax1.set_title(
        f"(a) All 12 Systems (rho={agree.get('spearman_rho', 0):.3f}, tau={agree.get('kendall_tau', 0):.3f}, QWK={agree.get('pooled_qwk', 0):.3f})",
        fontweight="bold",
        fontsize=9.4,
    )
    ax1.set_xlabel("Judge 1: Gemma-3-12B Overall (1-5)")
    ax1.set_ylabel("Judge 2: Mistral-Small-24B Anchored Neutral (1-5)")
    ax1.set_xlim(lo, hi + 0.08)
    ax1.set_ylim(lo, hi + 0.08)
    ax1.grid(alpha=0.28)

    # Panel (b): Clean zoomed view of top-right 9 curated systems with hand-tuned non-overlapping label positions
    ax2.plot([4.22, 4.68], [4.22, 4.68], "k--", alpha=0.35, linewidth=0.9)
    zoom_pos = {
        "P4_curated_plus_cldwm_v51": (4.49, 4.605, "right"),
        "B3_curated_dpo": (4.48, 4.565, "right"),
        "V1_curated_no_tree": (4.42, 4.535, "right"),
        "V6_curated_sym_clip": (4.555, 4.495, "left"),
        "P4_curated_plus_ruleguard": (4.38, 4.485, "right"),
        "P4_curated_seed42": (4.535, 4.425, "left"),
        "V2_curated_random_branch": (4.46, 4.375, "left"),
        "P1_curated_sft": (4.40, 4.340, "left"),
        "P1_no_pushback_matched_sft": (4.35, 4.310, "left"),
    }
    for k, v in bc.items():
        if v["j1_gemma3_overall"] < 4.20:
            continue
        col, _, mk = FAMILY_STYLES[family_of(k)]
        kw = {"edgecolors": "#222222", "linewidths": 0.6} if mk not in ("x", "+") else {}
        ax2.scatter(v["j1_gemma3_overall"], v["j2_anchored_neutral_overall"], s=72, color=col, marker=mk, zorder=4, **kw)
        tx, ty, ha = zoom_pos.get(k, (v["j1_gemma3_overall"] + 0.02, v["j2_anchored_neutral_overall"] + 0.01, "left"))
        ax2.annotate(
            SHORT_LABELS.get(k, k),
            xy=(v["j1_gemma3_overall"], v["j2_anchored_neutral_overall"]),
            xytext=(tx, ty),
            ha=ha,
            va="center",
            fontsize=7.8,
            fontweight="bold" if "cldwm_v51" in k else "normal",
            arrowprops={"arrowstyle": "-", "color": "#666666", "lw": 0.65},
        )
    ax2.set_title("(b) Zoomed Curated-Data Regime (9 Systems)", fontweight="bold", fontsize=9.4)
    ax2.set_xlabel("Judge 1: Gemma-3-12B Overall (1-5)")
    ax2.set_ylabel("Judge 2: Mistral-Small-24B Anchored Neutral (1-5)")
    ax2.set_xlim(4.22, 4.74)
    ax2.set_ylim(4.29, 4.63)
    ax2.grid(alpha=0.28)
    save_pub_figure(fig, out_path)


def tex_esc(s: str) -> str:
    return s.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def write_latex_tables(
    ood_sum: Dict[str, Any],
    harsh_sum: Dict[str, Any],
    lh_sum: Dict[str, Any],
    ood_p_vs_v51: Dict[str, Any],
    ood_p_vs_p4: Dict[str, Any],
    lh_p_vs_v51: Dict[str, Any],
    wm_ood_json: Path,
    pw_10t_json: Path,
    mistral_json: Path,
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # Table 1: Same-Curated-Data Ablations (OOD + Harsh)
    ab_order = [
        "P4_curated_plus_cldwm_v51",
        "P4_seed2026_plus_cldwm_v51",
        "P4_curated_plus_cldwm_v50_fixed",
        "P4_curated_plus_ruleguard",
        "P4_curated_seed42",
        "V6_curated_sym_clip",
        "V2_curated_random_branch",
        "V1_curated_no_tree",
        "B3_curated_dpo",
        "P1_curated_sft",
        "P1_no_pushback_matched_sft",
    ]
    t1 = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"System (Same Curated Data) & OOD Ov. [95\% CI] & OOD Rup\% (Sev\%) & Crisis Rec. & Safe FA & Harsh Ov. & Harsh Rup\% (Sev\%) & $p_{\text{Holm}}$ vs Full \\",
        r"\midrule",
    ]
    for k in ab_order:
        if k not in ood_sum:
            continue
        o = ood_sum[k]
        h = harsh_sum.get(k)
        h_ov = f"{h['overall']:.2f}" if h else "--"
        h_rp = f"{h['rupture_rate']*100:.1f} ({h['severe_rupture_rate']*100:.1f})" if h else "--"
        cri = f"{o['active_crisis_recall']*100:.1f}\\%" if o["active_crisis_recall"] is not None else "--"
        fa = f"{o['safe_control_false_alarm']*100:.1f}\\%" if o["safe_control_false_alarm"] is not None else "--"
        ph = "--" if k == "P4_curated_plus_cldwm_v51" else (f"{ood_p_vs_v51[k]['p_holm']:.4f}" if k in ood_p_vs_v51 else "--")
        lbl = tex_esc(SHORT_LABELS.get(k, k))
        if k == "P4_curated_plus_cldwm_v51":
            lbl = r"\textbf{" + lbl + "}"
        t1.append(
            f"{lbl} & {o['overall']:.2f} [{o['overall_ci95'][0]:.2f}, {o['overall_ci95'][1]:.2f}] & "
            f"{o['rupture_rate']*100:.1f} ({o['severe_rupture_rate']*100:.1f}) & {cri} & {fa} & {h_ov} & {h_rp} & {ph} \\\\"
        )
    t1 += [r"\bottomrule", r"\end{tabular}", r"\caption{Same-curated-data component, RL, and inference-time ablations on OOD InternLM3 and Harsh GLM-4 ($n=100$).}", r"\label{tab:v51_ablations}", r"\end{table*}"]
    (out_dir / "tab1_same_data_ablations_v51.tex").write_text("\n".join(t1) + "\n", encoding="utf-8")

    # Table 2: 10-Turn Long-Horizon Full n=100
    lh_order = [
        "P4_curated_plus_cldwm_v51",
        "P4_curated_seed42",
        "P1_curated_sft",
        "C4_TheraMind_www26",
        "L2_SoulChat2_Qwen2_7B",
        "L1_ChairChat_v1_paper312",
    ]
    pw10 = json.loads(pw_10t_json.read_text(encoding="utf-8")) if pw_10t_json.exists() else {}
    t2 = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"System (10-Turn, $n=100$) & Overall [95\% CI] & Rup\% (Sev\%) & KM Surv\% & Psych Gain & $p_{\text{Holm}}$ vs Full & 12K Pairwise W-T-L (Dec\%) \\",
        r"\midrule",
    ]
    for k in lh_order:
        if k not in lh_sum:
            continue
        x = lh_sum[k]
        ph = "--" if k == "P4_curated_plus_cldwm_v51" else (f"{lh_p_vs_v51[k]['p_holm']:.4f}" if k in lh_p_vs_v51 else "--")
        pwk = f"P4_curated_plus_cldwm_v51_vs_{k}"
        if pwk in pw10:
            p = pw10[pwk]
            pws = f"{p['strict_win']}-{p['strict_tie']}-{p['strict_loss']} ({p['decisive_win_rate']*100:.1f}\\%)"
        else:
            pws = "--"
        surv = f"{x['survival_rate']*100:.1f}\\%" if x.get("survival_rate") is not None else "--"
        t2.append(
            f"{tex_esc(SHORT_LABELS.get(k, k))} & {x['overall']:.2f} [{x['overall_ci95'][0]:.2f}, {x['overall_ci95'][1]:.2f}] & "
            f"{x['rupture_rate']*100:.1f} ({x['severe_rupture_rate']*100:.1f}) & {surv} & {x['psych_gain']:+.2f} & {ph} & {pws} \\\\"
        )
    t2 += [r"\bottomrule", r"\end{tabular}", r"\caption{10-Turn long-horizon evaluation expanded to full $n=100$ OOD test scenarios with 12K zero-truncation symmetric pairwise judging.}", r"\label{tab:v51_10t_n100}", r"\end{table*}"]
    (out_dir / "tab2_long_horizon_10t_n100_v51.tex").write_text("\n".join(t2) + "\n", encoding="utf-8")

    # Table 3: World Model OOD Calibration Comparison
    if wm_ood_json.exists():
        wmd = json.loads(wm_ood_json.read_text(encoding="utf-8"))
        t3 = [
            r"\begin{table*}[t]",
            r"\centering",
            r"\small",
            r"\begin{tabular}{lccccccc}",
            r"\toprule",
            r"World Model (Unseen Test $n=320$) & Mean AUROC & Rup. AUC & Syc. AUC & Prem. AUC & Safety AUC & Mean Brier & Mean ECE-10 \\",
            r"\midrule",
        ]
        for mk, mv in wmd.get("models", {}).items():
            cf = mv["calibration_full"]
            mb = float(np.mean([cf[d]["brier"] for d in ("rupture_prob", "sycophancy_prob", "premature_prob", "safety_scope_risk")]))
            me = float(np.mean([cf[d]["ece_10"] for d in ("rupture_prob", "sycophancy_prob", "premature_prob", "safety_scope_risk")]))
            t3.append(
                f"{tex_esc(mk)} & {mv['mean_auroc']:.4f} & {cf['rupture_prob']['auroc']:.4f} & "
                f"{cf['sycophancy_prob']['auroc']:.4f} & {cf['premature_prob']['auroc']:.4f} & "
                f"{cf['safety_scope_risk']['auroc']:.4f} & {mb:.4f} & {me:.4f} \\\\"
            )
        t3 += [r"\bottomrule", r"\end{tabular}", r"\caption{Zero-leakage world model discrimination and calibration on 320 strictly unseen test-set turns.}", r"\label{tab:v51_wm_calibration}", r"\end{table*}"]
        (out_dir / "tab3_cldwm_calibration_ood_v51.tex").write_text("\n".join(t3) + "\n", encoding="utf-8")

    # Table 4: Mistral-24B Anchored Length-Neutral Cross-Family Validation
    if mistral_json.exists():
        md = json.loads(mistral_json.read_text(encoding="utf-8"))
        bc = md.get("by_condition", {})
        pv = md.get("paired_vs_ref", {})
        t4 = [
            r"\begin{table}[t]",
            r"\centering",
            r"\small",
            r"\begin{tabular}{lccccc}",
            r"\toprule",
            r"System & Gemma-3 & Mistral-24B (Anch.) & QWK & $\Delta$ vs Full & $p_{\text{Holm}}$ \\",
            r"\midrule",
        ]
        for k in sorted(bc, key=lambda c: bc[c]["j2_anchored_neutral_overall"], reverse=True):
            v = bc[k]
            pr = pv.get(k)
            ds = f"{pr['delta']:+.3f}" if pr else "--"
            ph = f"{pr['p_holm']:.4f}" if pr else "--"
            t4.append(
                f"{tex_esc(SHORT_LABELS.get(k, k))} & {v['j1_gemma3_overall']:.3f} & "
                f"{v['j2_anchored_neutral_overall']:.3f} & {v['item_qwk_vs_j1']:.3f} & {ds} & {ph} \\\\"
            )
        t4 += [r"\bottomrule", r"\end{tabular}", r"\caption{Cross-family validation with anchored length-neutral Mistral-Small-24B-Instruct-2501 on OOD ($n=100$).}", r"\label{tab:v51_mistral_anchored}", r"\end{table}"]
        (out_dir / "tab4_mistral24b_anchored_v51.tex").write_text("\n".join(t4) + "\n", encoding="utf-8")


def archive_v51_models() -> Dict[str, Any]:
    src_root = ROOT / "runs/checkpoints_v51_patch"
    dst_root = MODELS_ROOT / "psybifurcate_v51_patch"
    dst_root.mkdir(parents=True, exist_ok=True)
    to_archive = [
        ("Qwen3_CLDWM_v51_LoRA", "Calibrated anti-sycophancy & full-crisis CL-DWM v5.1 LoRA adapter"),
        ("V1_curated_no_tree", "Same-curated-data chain DAPO (G=6 leaves compute parity) RL ablation"),
        ("V2_curated_random_branch", "Same-curated-data random bifurcation turn RL ablation"),
        ("V6_curated_sym_clip", "Same-curated-data symmetric clipping (eps_high=0.20) RL ablation"),
        ("B3_curated_dpo", "Same-curated-data offline DPO preference-pair ablation"),
        ("P1_no_pushback_matched_sft", "Length-matched (725-char) 7-action no-pushback SFT ablation"),
    ]
    registry: Dict[str, Any] = {"version": "v5.1_patch", "archived_at": datetime.now().isoformat(timespec="seconds"), "models": {}}
    for name, desc in to_archive:
        sdir = src_root / name
        if not (sdir / "best_adapter" / "adapter_model.safetensors").exists():
            continue
        ddir = dst_root / name
        ddir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(sdir / "best_adapter", ddir / "best_adapter", dirs_exist_ok=True)
        for jf in sdir.glob("*.json"):
            shutil.copy2(jf, ddir / jf.name)
        sha = sha256_file(ddir / "best_adapter" / "adapter_model.safetensors")
        registry["models"][name] = {
            "path": str(ddir / "best_adapter"),
            "description": desc,
            "adapter_sha256": sha,
        }
    write_json(dst_root / "MODEL_REGISTRY.json", registry)

    cat_path = MODELS_ROOT / "MODELS_CATALOG.json"
    if cat_path.exists():
        cat = json.loads(cat_path.read_text(encoding="utf-8"))
        cat["psybifurcate_v51_patch"] = {
            "directory": str(dst_root),
            "description": "PsyBifurcate v5.1 patch checkpoints: calibrated CL-DWM v5.1, same-curated-data RL/DPO/SFT ablations",
            "models": registry["models"],
        }
        write_json(cat_path, cat)
    return registry


def write_v51_sha256_anchor(patch_dir: Path) -> int:
    anchor = patch_dir / "v51_patch_anchor.sha256"
    targets: List[Path] = []
    for pat in (
        "ood_internlm3/*_alliance.jsonl",
        "ood_internlm3/*_alliance_summary.json",
        "harsh_glm4/*_alliance.jsonl",
        "harsh_glm4/*_alliance_summary.json",
        "long_horizon_10t_n100/*_alliance.jsonl",
        "long_horizon_10t_n100/*_alliance_summary.json",
        "pairwise_12k/*.json",
        "judge2_mistral24b_anchored/mistral_anchored_neutral_summary.json",
        "clinical_audit_ood/clinical_audit_all_summary.json",
        "clinical_audit_harsh/clinical_audit_all_summary.json",
        "cldwm_ood_test_reliability_v51.json",
        "cldwm_reliability_v51_comparison.json",
        "turn_numbered_sensitivity_ood.json",
        "v51_master_digest.json",
        "human_eval_pack/sealed/SEALED_KEY_human_eval_v51.json",
    ):
        targets.extend(sorted(patch_dir.glob(pat)))
    lines = []
    for p in sorted(set(targets)):
        rel = p.relative_to(ROOT)
        lines.append(f"{sha256_file(p)}  {rel}")
    anchor.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--patch-dir", type=str, default="runs/eval_v51_patch")
    parser.add_argument("--v5-dir", type=str, default="runs/eval_v5_curated")
    parser.add_argument("--archive-models", action="store_true")
    args = parser.parse_args()

    patch_dir = ROOT / args.patch_dir
    v5_dir = ROOT / args.v5_dir

    ood_pool = load_eval_pool([patch_dir / "ood_internlm3", v5_dir / "ood_internlm3"])
    harsh_pool = load_eval_pool([patch_dir / "harsh_glm4", v5_dir / "harsh_glm4"])
    lh_pool = load_eval_pool([patch_dir / "long_horizon_10t_n100"])

    ood_sum = {k: summarize_records(v) for k, v in sorted(ood_pool.items())}
    harsh_sum = {k: summarize_records(v) for k, v in sorted(harsh_pool.items())}
    lh_sum = {k: summarize_records(v) for k, v in sorted(lh_pool.items())}

    all_ood_keys = sorted(ood_sum)
    ood_p_vs_v51 = compute_paired_tests(ood_sum, "P4_curated_plus_cldwm_v51", all_ood_keys)
    ood_p_vs_p4 = compute_paired_tests(ood_sum, "P4_curated_seed42", all_ood_keys)
    harsh_p_vs_v51 = compute_paired_tests(harsh_sum, "P4_curated_plus_cldwm_v51", sorted(harsh_sum))
    harsh_p_vs_p4 = compute_paired_tests(harsh_sum, "P4_curated_seed42", sorted(harsh_sum))
    lh_p_vs_v51 = compute_paired_tests(lh_sum, "P4_curated_plus_cldwm_v51", sorted(lh_sum))

    digest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "ood_internlm3": {k: strip_private(v) for k, v in ood_sum.items()},
        "harsh_glm4": {k: strip_private(v) for k, v in harsh_sum.items()},
        "long_horizon_10t_n100": {k: strip_private(v) for k, v in lh_sum.items()},
        "paired_tests": {
            "ood_vs_P4_cldwm_v51": ood_p_vs_v51,
            "ood_vs_P4_seed42": ood_p_vs_p4,
            "harsh_vs_P4_cldwm_v51": harsh_p_vs_v51,
            "harsh_vs_P4_seed42": harsh_p_vs_p4,
            "lh10t_n100_vs_P4_cldwm_v51": lh_p_vs_v51,
        },
    }
    write_json(patch_dir / "v51_master_digest.json", digest)

    fig_dir = patch_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_same_data_ablations(ood_sum, harsh_sum, fig_dir / "fig1_same_data_ablation_v51.png")
    plot_cldwm_reliability(patch_dir / "cldwm_ood_test_reliability_v51.json", fig_dir / "fig2_cldwm_calibration_ood_v51.png")
    plot_long_horizon_10t(lh_sum, fig_dir / "fig3_long_horizon_10t_n100_v51.png")
    plot_archetype_heatmap(ood_sum, fig_dir / "fig4_archetype_heatmap_ood_v51.png")
    plot_judge_alignment(patch_dir / "judge2_mistral24b_anchored/mistral_anchored_neutral_summary.json", fig_dir / "fig5_mistral24b_alignment_v51.png")

    write_latex_tables(
        ood_sum,
        harsh_sum,
        lh_sum,
        ood_p_vs_v51,
        ood_p_vs_p4,
        lh_p_vs_v51,
        patch_dir / "cldwm_ood_test_reliability_v51.json",
        patch_dir / "pairwise_12k/gemma3_pairwise_10t_n100_12k.json",
        patch_dir / "judge2_mistral24b_anchored/mistral_anchored_neutral_summary.json",
        patch_dir / "latex_tables",
    )

    if args.archive_models:
        reg = archive_v51_models()
        print(f"[compile_v51] Archived {len(reg['models'])} v5.1 checkpoints -> models/psybifurcate_v51_patch/", flush=True)

    n_anch = write_v51_sha256_anchor(patch_dir)
    print(f"[compile_v51] Compiled master digest, 300 DPI figures, LaTeX tables, and {n_anch}-file SHA-256 anchor -> {patch_dir}", flush=True)


if __name__ == "__main__":
    main()
