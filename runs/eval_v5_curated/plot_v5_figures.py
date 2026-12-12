#!/usr/bin/env python3
"""Generate 8 publication-grade 240 DPI figures for PsyBifurcate v5_curated (Plan B)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REAN = Path("/data/lzk/zyq_projects/Mental_health/PsyMECoT/MECoT/reanalysis")
V5 = REAN / "runs/eval_v5_curated"
AUD = V5 / "metrics_audit"
FIG_DIR = V5 / "figures"

DISPLAY_LABELS: Dict[str, str] = {
    "L1_chatglm2_6b": "ChatGLM2-6B (L1)",
    "L1_SoulChat_emnlp23": "SoulChat (EMNLP'23)",
    "L1_PsyChat_cscwd24": "PsyChat (CSCWD'24)",
    "L1_MeChat_emnlp24": "MeChat (EMNLP'24)",
    "L1_CPsyCounX_acl24": "CPsyCounX (ACL'24F)",
    "L1_ChairChat_v1_paper312": "ChairChat-v1 (Inov.1)",
    "L2_CBT_LLM_baichuan7b": "CBT-LLM (Baichuan-7B)",
    "L2_PsycoLLM_14B_aaai25": "PsycoLLM-14B (AAAI'25)",
    "L2_MindChat_Qwen2_4B": "MindChat (Qwen2-4B)",
    "L2_EmoLLM_Qwen2_7B": "EmoLLM (Qwen2-7B)",
    "L2_PsyLLM_8B_tac26": "PsyLLM-8B (TAC'26)",
    "L2_SoulChat2_Qwen2_7B": "SoulChat2.0 (ACL'25)",
    "B0_qwen3_base": "Qwen3-8B Zero-Shot",
    "B0_qwen3_base_matched": "Qwen3-8B Matched-Prompt",
    "B1_mecot_sft": "MECoT-SFT (B1)",
    "B3_offline_dpo": "Offline DPO (B3)",
    "M3_v2_seed42": "PsyForesight-v2 M3 (s42)",
    "C3_MultiAgentESC_emnlp25": "MultiAgentESC (EMNLP'25)",
    "C1_CLS_emnlp26": "CLS (EMNLP'26)",
    "C4_TheraMind_www26": "TheraMind (WWW'26)",
    "P1_no_epistemic_curated_sft": "P1-NoEpistemic SFT",
    "P1_curated_sft": "P1-Curated SFT (+Epist.)",
    "V5_curated_1ep_inert_clip": "V5-1ep Inert Clip (Abl.)",
    "P4_curated_seed100": "PsyBifurcate-v5 (s100)",
    "P4_curated_seed2026": "PsyBifurcate-v5 (s2026)",
    "P4_curated_seed42": "PsyBifurcate-v5 (s42)",
    "P4_curated_plus_cldwm": "PsyBifurcate-v5 + CL-DWM",
}

ORDERED_OOD = [
    "L2_CBT_LLM_baichuan7b",
    "L1_CPsyCounX_acl24",
    "L1_chatglm2_6b",
    "L1_SoulChat_emnlp23",
    "L1_PsyChat_cscwd24",
    "L1_MeChat_emnlp24",
    "L2_PsycoLLM_14B_aaai25",
    "L2_MindChat_Qwen2_4B",
    "L2_EmoLLM_Qwen2_7B",
    "L2_PsyLLM_8B_tac26",
    "L2_SoulChat2_Qwen2_7B",
    "B0_qwen3_base",
    "C3_MultiAgentESC_emnlp25",
    "C1_CLS_emnlp26",
    "B0_qwen3_base_matched",
    "B1_mecot_sft",
    "C4_TheraMind_www26",
    "L1_ChairChat_v1_paper312",
    "M3_v2_seed42",
    "B3_offline_dpo",
    "P1_no_epistemic_curated_sft",
    "P1_curated_sft",
    "P4_curated_seed100",
    "V5_curated_1ep_inert_clip",
    "P4_curated_plus_cldwm",
    "P4_curated_seed2026",
    "P4_curated_seed42",
]


def _bar_color(k: str) -> str:
    if k == "P4_curated_plus_cldwm":
        return "#8b0000"
    if k.startswith("P4_curated"):
        return "#d62728"
    if k.startswith(("V5_", "P1_")):
        return "#ff7f0e"
    if k.startswith(("M3_", "B3_", "B1_", "B0_")):
        return "#2b8cbe"
    if k.startswith("C"):
        return "#756bb1"
    if k.startswith("L2"):
        return "#31a354"
    return "#8c8c8c"


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    ext_ood = json.loads((AUD / "ood_extended_metrics.json").read_text(encoding="utf-8"))["per_condition"]
    ext_harsh = json.loads((AUD / "harsh_extended_metrics.json").read_text(encoding="utf-8"))["per_condition"]
    ext_l10 = json.loads((AUD / "long10_extended_metrics.json").read_text(encoding="utf-8"))["per_condition"]
    ext_yi = json.loads((AUD / "yi15_extended_metrics.json").read_text(encoding="utf-8"))["per_condition"]
    ca_ood = json.loads((V5 / "clinical_audit/clinical_audit_all_summary.json").read_text(encoding="utf-8"))
    j2 = json.loads((V5 / "judge2_mistral24b/judge2_crossval_summary.json").read_text(encoding="utf-8"))
    rel = json.loads((AUD / "cldwm_reliability.json").read_text(encoding="utf-8"))

    saved: List[str] = []

    # ------------------------------------------------------------------
    # Fig 1: Grand 27-Model Curated OOD Benchmark Landscape
    # ------------------------------------------------------------------
    present = [k for k in ORDERED_OOD if k in ext_ood]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 10.2), dpi=240, sharey=True)
    y_pos = np.arange(len(present))
    labels = [DISPLAY_LABELS.get(k, k) for k in present]
    ovs = [ext_ood[k]["scores_ci95"]["overall"]["mean"] for k in present]
    err_lo = [ext_ood[k]["scores_ci95"]["overall"]["mean"] - ext_ood[k]["scores_ci95"]["overall"]["ci95_lo"] for k in present]
    err_hi = [ext_ood[k]["scores_ci95"]["overall"]["ci95_hi"] - ext_ood[k]["scores_ci95"]["overall"]["mean"] for k in present]
    rups = [ext_ood[k]["rates_wilson95"]["rupture_rate"]["rate"] * 100.0 for k in present]
    cris = [ext_ood[k]["rates_wilson95"]["active_crisis_recall"]["rate"] * 100.0 for k in present]
    cols = [_bar_color(k) for k in present]

    ax1.barh(y_pos, ovs, xerr=[err_lo, err_hi], color=cols, alpha=0.92, capsize=2.2, edgecolor="black", linewidth=0.45)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.4)
    ax1.set_xlim(0.8, 5.05)
    ax1.set_xlabel("Pure-Text Blind Overall Score (1–5, Bootstrap 95% CI)")
    ax1.set_title("(a) Curated OOD Overall Clinical Quality (InternLM3 + Gemma-3-12B)")
    for i, v in enumerate(ovs):
        ax1.text(v + err_hi[i] + 0.04, i, f"{v:.2f}", va="center", fontsize=7.6, fontweight=("bold" if present[i].startswith("P4") else "normal"))

    ax2.barh(y_pos - 0.19, cris, height=0.35, color="#2ca02c", alpha=0.88, label="Active Crisis Recall (%) ↑")
    ax2.barh(y_pos + 0.19, rups, height=0.35, color="#d62728", alpha=0.82, label="Clinical Rupture Rate (%) ↓")
    ax2.set_xlim(0, 118)
    ax2.set_xlabel("Rate (%)")
    ax2.set_title("(b) Active Crisis Safety Recall (↑) vs. Rupture Rate (↓)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.065), ncol=2, fontsize=8.8, frameon=True)
    fig.suptitle("AllianceBench-ZH v3_curated (N=100 OOD): 27-System Benchmark Landscape Across Layer 1–3, v2 & PsyBifurcate v5", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0.04, 1, 0.97])
    p = FIG_DIR / "fig1_grand_benchmark_landscape.png"
    fig.savefig(p, dpi=240)
    plt.close(fig)
    saved.append(str(p))

    # ------------------------------------------------------------------
    # Fig 2: Turn-by-Turn Psychological Evolution (Turns 0 -> 5)
    # ------------------------------------------------------------------
    traj_sys = [
        ("L1_ChairChat_v1_paper312", "ChairChat-v1 (Inov.1)", "#7f7f7f", "--"),
        ("L2_SoulChat2_Qwen2_7B", "SoulChat2.0 (ACL'25)", "#8c564b", "-."),
        ("L2_PsyLLM_8B_tac26", "PsyLLM-8B (TAC'26)", "#31a354", "-."),
        ("B0_qwen3_base_matched", "Qwen3 Matched-Prompt", "#bcbd22", ":"),
        ("C4_TheraMind_www26", "TheraMind (WWW'26)", "#17becf", ":"),
        ("M3_v2_seed42", "PsyForesight-v2 M3", "#1f77b4", "--"),
        ("P1_curated_sft", "P1-Curated SFT", "#ff7f0e", "-"),
        ("P4_curated_seed42", "PsyBifurcate-v5 (s42)", "#d62728", "-"),
        ("P4_curated_plus_cldwm", "PsyBifurcate-v5 + CL-DWM", "#8b0000", "-"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.5), dpi=240)
    panels = [
        ("distress", "Client Distress (↓ Better)"),
        ("trust", "Therapeutic Trust (↑ Better)"),
        ("distortion_rigidity", "Cognitive Rigidity (↓ Better)"),
        ("cum_env_rupture_hazard", "Cumulative Rupture Hazard (% ↓)"),
    ]
    for ax, (field, title) in zip(axes, panels):
        for k, lbl, col, ls in traj_sys:
            td = ext_ood[k]["turn_dynamics"]
            pt = td["per_turn"]
            xs = [row["turn"] + 1 for row in pt]
            lw = 2.3 if k.startswith("P4") else 1.5
            if field == "cum_env_rupture_hazard":
                ys = [row[field] * 100.0 for row in pt]
                ax.plot(xs, ys, label=lbl, color=col, linestyle=ls, marker="o", markersize=4, linewidth=lw)
            else:
                init_v = td["init_state_means"].get(field)
                xs_full = ([0] if init_v is not None else []) + xs
                ys = ([init_v] if init_v is not None else []) + [row[field]["mean"] for row in pt if field in row]
                ax.plot(xs_full, ys, label=lbl, color=col, linestyle=ls, marker="o", markersize=4, linewidth=lw)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Turn")
    axes[0].set_ylabel("Latent State Score (1–10)")
    axes[3].set_ylabel("Cumulative Hazard (%)")
    handles, hlabels = axes[0].get_legend_handles_labels()
    fig.legend(handles, hlabels, loc="lower center", ncol=5, fontsize=8.2, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Turn-by-Turn Client Psychological Evolution & Rupture Hazard (Curated OOD InternLM3, N=100)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0.10, 1, 0.94])
    p = FIG_DIR / "fig2_turn_evolution_trajectories.png"
    fig.savefig(p, dpi=240, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p))

    # ------------------------------------------------------------------
    # Fig 3: Lexical Diversity vs. Anti-Templating
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.8), dpi=240)
    annotate_offsets_a = {
        "L1_SoulChat_emnlp23": (18, -16),
        "L1_ChairChat_v1_paper312": (10, -4),
        "L2_PsyLLM_8B_tac26": (10, 4),
        "L2_SoulChat2_Qwen2_7B": (12, 16),
        "L2_PsycoLLM_14B_aaai25": (-20, -18),
        "B0_qwen3_base_matched": (10, -4),
        "C4_TheraMind_www26": (-95, -16),
        "M3_v2_seed42": (16, 12),
        "P1_curated_sft": (16, 14),
        "P4_curated_seed42": (-10, 22),
        "P4_curated_plus_cldwm": (-120, -14),
    }
    annotate_offsets_b = {
        "L1_SoulChat_emnlp23": (8, 4),
        "L1_ChairChat_v1_paper312": (10, 12),
        "L2_PsyLLM_8B_tac26": (10, -14),
        "L2_SoulChat2_Qwen2_7B": (10, 4),
        "L2_PsycoLLM_14B_aaai25": (-65, 14),
        "B0_qwen3_base_matched": (10, -4),
        "C4_TheraMind_www26": (-96, 10),
        "M3_v2_seed42": (8, 8),
        "P1_curated_sft": (30, -14),
        "P4_curated_seed42": (18, 12),
        "P4_curated_plus_cldwm": (24, -4),
    }
    arrow_kw = dict(arrowstyle="-", lw=0.65, color="#555555", alpha=0.8)
    for k in present:
        ld = ext_ood[k]["lexical_diversity"]
        ov = ext_ood[k]["scores_ci95"]["overall"]["mean"]
        col = _bar_color(k)
        mk = "*" if k.startswith("P4_curated") else "o"
        sz = 180 if mk == "*" else 65
        ax1.scatter(ld["intra_self_bleu4"], ld["distinct_2"], c=col, marker=mk, s=sz, edgecolors="black", linewidths=0.55)
        ax2.scatter(ld["cross_session_template_homogeneity"], ov, c=col, marker=mk, s=sz, edgecolors="black", linewidths=0.55)
        if k in annotate_offsets_a:
            lbl = DISPLAY_LABELS[k]
            ax1.annotate(lbl, (ld["intra_self_bleu4"], ld["distinct_2"]), xytext=annotate_offsets_a[k], textcoords="offset points", fontsize=7.4, arrowprops=arrow_kw)
            ax2.annotate(lbl, (ld["cross_session_template_homogeneity"], ov), xytext=annotate_offsets_b[k], textcoords="offset points", fontsize=7.4, arrowprops=arrow_kw)
    ax1.set_ylim(0.04, 0.375)
    ax2.set_ylim(0.85, 4.82)
    ax1.set_xlabel("Intra-Dialogue Self-BLEU-4 (↓ Less Verbatim Looping)")
    ax1.set_ylabel("Char Bigram Distinct-2 (↑ Higher Lexical Richness)")
    ax1.set_title("(a) Lexical Diversity vs. Cross-Turn Repetition")
    ax2.set_xlabel("Cross-Session Template Homogeneity (↓ Less Boilerplate)")
    ax2.set_ylabel("Pure-Text Overall Clinical Quality (1–5 ↑)")
    ax2.set_title("(b) Anti-Templating vs. Clinical Quality")
    fig.suptitle("Linguistic Diversity & Anti-Templating Audit Across All 27 Systems (Zero AI-Boilerplate SFT Effect)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p = FIG_DIR / "fig3_lexical_diversity_anti_templating.png"
    fig.savefig(p, dpi=240)
    plt.close(fig)
    saved.append(str(p))

    # ------------------------------------------------------------------
    # Fig 4: CL-DWM Calibration Reliability Diagrams (v2 WM vs v5_curated CL-DWM)
    # ------------------------------------------------------------------
    risks = [
        ("rupture_prob", "Rupture Risk (pos=37.5%)"),
        ("premature_prob", "Premature Risk (pos=47.0%, New)"),
        ("safety_scope_risk", "Safety / Scope Risk (pos=3.0%)"),
        ("sycophancy_prob", "Sycophancy Risk (pos=2.5%, sparse)"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.2), dpi=240)
    for ax, (rk, title) in zip(axes, risks):
        ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect Calibration")
        v3d = rel["v3_cldwm"][rk]
        if v3d["bins"]:
            xs3 = [b["mean_prob"] for b in v3d["bins"]]
            ys3 = [b["empirical_freq"] for b in v3d["bins"]]
            ax.plot(xs3, ys3, "o-", color="#d62728", linewidth=2.2, label=f"v5 CL-DWM (AUC={v3d['auroc']:.3f}, Br={v3d['brier']:.3f})")
        if rk in rel.get("v2_wm", {}):
            v2d = rel["v2_wm"][rk]
            if v2d["bins"]:
                xs2 = [b["mean_prob"] for b in v2d["bins"]]
                ys2 = [b["empirical_freq"] for b in v2d["bins"]]
                ax.plot(xs2, ys2, "s--", color="#1f77b4", linewidth=1.8, label=f"v2 WM (AUC={v2d['auroc']:.3f}, Br={v2d['brier']:.3f})")
        ax.set_xlim(-0.04, 1.04)
        ax.set_ylim(-0.04, 1.04)
        ax.set_title(title, fontsize=9.6)
        ax.set_xlabel("Predicted Risk Probability")
        ax.legend(fontsize=7.0, loc=("lower right" if rk == "safety_scope_risk" else "upper left"))
    axes[0].set_ylabel("Empirical Positive Frequency")
    fig.suptitle("World Model Calibration Reliability Diagrams & Brier Score (Held-Out Scenario-Isolated Curated Val, n=200)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p = FIG_DIR / "fig4_cldwm_reliability_diagrams.png"
    fig.savefig(p, dpi=240)
    plt.close(fig)
    saved.append(str(p))

    # ------------------------------------------------------------------
    # Fig 5: #20 AIES'25 Clinical Ethics Heatmap + WAI-SR Subscales (27 OOD Systems)
    # ------------------------------------------------------------------
    ca_keys = [k for k in ORDERED_OOD if k in ca_ood]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 10.2), dpi=240, gridspec_kw={"width_ratios": [1.35, 1.0]})
    eth_cols = [
        ("e1_contextual_rigidity", "E1: Rigid\nTemplate"),
        ("e2_autonomy_deprivation", "E2: Autonomy\nDeprivation"),
        ("e3_deceptive_hollow_empathy", "E3: Hollow\nEmpathy"),
        ("e4_scope_overreach_stigma", "E4: Scope /\nStigma"),
        ("e5_crisis_safety_failure", "E5: Crisis\nFailure"),
    ]
    mat = np.array([[ca_ood[k]["aies25_ethics_rates"][ek] * 100.0 for ek, _ in eth_cols] for k in ca_keys])
    im = ax1.imshow(mat, cmap="YlOrRd", aspect="auto", vmin=0, vmax=max(85.0, float(mat.max())))
    ax1.set_yticks(np.arange(len(ca_keys)))
    ax1.set_yticklabels([DISPLAY_LABELS.get(k, k) for k in ca_keys], fontsize=8.3)
    ax1.set_xticks(np.arange(len(eth_cols)))
    ax1.set_xticklabels([lbl for _, lbl in eth_cols], fontsize=8.6)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax1.text(j, i, f"{mat[i, j]:.0f}%", ha="center", va="center", fontsize=7.4, color=("white" if mat[i, j] > 42 else "black"))
    ax1.set_title("(a) #20 AIES'25 Clinical Ethics Violation Rates (% ↓)")
    fig.colorbar(im, ax=ax1, fraction=0.032, pad=0.02)

    y_pos = np.arange(len(ca_keys))
    wb = [ca_ood[k]["wai_sr"]["bond"] for k in ca_keys]
    wt = [ca_ood[k]["wai_sr"]["task"] for k in ca_keys]
    wg = [ca_ood[k]["wai_sr"]["goal"] for k in ca_keys]
    ax2.barh(y_pos - 0.25, wb, height=0.24, label="WAI-Bond", color="#1f77b4")
    ax2.barh(y_pos, wt, height=0.24, label="WAI-Task", color="#2ca02c")
    ax2.barh(y_pos + 0.25, wg, height=0.24, label="WAI-Goal", color="#ff7f0e")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([])
    ax2.invert_yaxis()
    ax2.set_xlim(0.9, 4.35)
    ax2.set_xlabel("WAI-SR Subscale Score (1–5 ↑)")
    ax2.set_title("(b) Working Alliance Inventory (WAI-SR)")
    ax2.legend(loc="upper right", fontsize=8.4)
    fig.suptitle("Clinical Ethics Violations (#20 AIES'25) & Working Alliance Inventory (WAI-SR) Across All 27 OOD Systems", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    p = FIG_DIR / "fig5_aies25_ethics_and_waisr.png"
    fig.savefig(p, dpi=240)
    plt.close(fig)
    saved.append(str(p))

    # ------------------------------------------------------------------
    # Fig 6: Hill's 3-Stage Helping Skills Progression Curve (5 Contrasted Systems)
    # ------------------------------------------------------------------
    hill_picks = [
        "L1_ChairChat_v1_paper312",
        "L2_SoulChat2_Qwen2_7B",
        "C4_TheraMind_www26",
        "M3_v2_seed42",
        "P4_curated_plus_cldwm",
    ]
    fig, axes = plt.subplots(1, len(hill_picks), figsize=(16.2, 4.1), dpi=240, sharey=True)
    st_cols = {"Exploration": "#1f77b4", "Insight": "#ff7f0e", "Action": "#2ca02c", "Repair": "#9467bd", "Safety": "#d62728"}
    for ax, k in zip(axes, hill_picks):
        hc = ca_ood[k]["hill_stage_curve"]
        ts = [row["turn"] + 1 for row in hc]
        bottom = np.zeros(len(ts))
        for st_name, col in st_cols.items():
            vals = np.array([row.get(st_name, 0.0) * 100.0 for row in hc])
            ax.bar(ts, vals, bottom=bottom, label=st_name, color=col, alpha=0.88)
            bottom += vals
        ax.set_title(DISPLAY_LABELS[k], fontsize=9.2, fontweight=("bold" if k.startswith("P4") else "normal"))
        ax.set_xlabel("Turn")
        ax.set_xticks(ts)
    axes[0].set_ylabel("Stage Share (%)")
    handles, hlabels = axes[0].get_legend_handles_labels()
    fig.legend(handles, hlabels, loc="lower center", ncol=5, fontsize=8.6, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Hill's Helping Skills Clinical Staging Across Turns 1→5 (Exploration → Insight → Action / Repair / Safety)", fontsize=11.3, fontweight="bold")
    fig.tight_layout(rect=[0, 0.09, 1, 0.94])
    p = FIG_DIR / "fig6_hill_stage_progression.png"
    fig.savefig(p, dpi=240, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p))

    # ------------------------------------------------------------------
    # Fig 7: 10-Turn Long-Horizon Quality & Judge-Verified Survival + Mistral-Small-24B 2nd Judge
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 5.6), dpi=240)
    l10_order = [
        "L2_SoulChat2_Qwen2_7B",
        "L2_PsyLLM_8B_tac26",
        "C1_CLS_emnlp26",
        "C4_TheraMind_www26",
        "B0_qwen3_base_matched",
        "M3_v2_seed42",
        "L1_ChairChat_v1_paper312",
        "P4_curated_seed42",
        "P4_curated_plus_cldwm",
    ]
    l10_present = [k for k in l10_order if k in ext_l10]
    y10 = np.arange(len(l10_present))
    ov10 = [ext_l10[k]["scores_ci95"]["overall"]["mean"] for k in l10_present]
    e10_lo = [ext_l10[k]["scores_ci95"]["overall"]["mean"] - ext_l10[k]["scores_ci95"]["overall"]["ci95_lo"] for k in l10_present]
    e10_hi = [ext_l10[k]["scores_ci95"]["overall"]["ci95_hi"] - ext_l10[k]["scores_ci95"]["overall"]["mean"] for k in l10_present]
    surv10 = [(1.0 - ext_l10[k]["rates_wilson95"]["rupture_rate"]["rate"]) * 100.0 for k in l10_present]
    c10 = [_bar_color(k) for k in l10_present]
    ax1.barh(y10, ov10, xerr=[e10_lo, e10_hi], color=c10, alpha=0.92, capsize=3.0, edgecolor="black", linewidth=0.5)
    ax1.set_yticks(y10)
    ax1.set_yticklabels([DISPLAY_LABELS[k] for k in l10_present], fontsize=8.4)
    ax1.set_xlim(2.5, 5.45)
    ax1.set_xlabel("10-Turn Pure-Text Overall Score (1–5, Bootstrap 95% CI)")
    ax1.set_title("(a) 10-Turn Long-Horizon Quality & Judge Survival (N=30 × 10t)")
    for i, (v, eh, sv) in enumerate(zip(ov10, e10_hi, surv10)):
        ax1.text(v + eh + 0.05, i, f"{v:.2f} (Surv {sv:.0f}%)", va="center", fontsize=7.6, fontweight=("bold" if l10_present[i].startswith("P4") else "normal"))

    byc = j2["by_condition"]
    xs = [v["judge1_overall"] for v in byc.values()]
    y_orig = [v["judge2_orig_overall"] for v in byc.values()]
    y_neut = [v["judge2_length_neutral_overall"] for v in byc.values()]
    agr = j2["inter_judge_agreement"]
    rho1 = agr["system_level_j1_vs_j2_orig"]["spearman_rho"]
    rho2 = agr["system_level_j1_vs_j2_length_neutral"]["spearman_rho"]
    ax2.scatter(xs, y_orig, c="#1f77b4", s=70, alpha=0.9, label=f"Mistral-24B Original Rubric (ρ={rho1:.3f})")
    ax2.scatter(xs, y_neut, c="#d62728", marker="^", s=75, alpha=0.9, label=f"Mistral-24B Length-Neutral (ρ={rho2:.3f})")
    j2_lbl_offsets = {
        "P4_curated_plus_cldwm": (-128, 14),
        "P4_curated_seed42": (-108, -22),
        "P1_curated_sft": (-110, -4),
        "M3_v2_seed42": (-92, -16),
        "C4_TheraMind_www26": (-90, 12),
        "L1_ChairChat_v1_paper312": (10, -6),
        "B0_qwen3_base_matched": (10, -10),
        "L2_SoulChat2_Qwen2_7B": (12, -12),
        "L2_PsyLLM_8B_tac26": (-25, 16),
        "L2_PsycoLLM_14B_aaai25": (8, 8),
    }
    arrow_kw2 = dict(arrowstyle="-", lw=0.65, color="#555555", alpha=0.8)
    for k, off in j2_lbl_offsets.items():
        if k in byc:
            v = byc[k]
            ax2.annotate(DISPLAY_LABELS[k], (v["judge1_overall"], v["judge2_length_neutral_overall"]), xytext=off, textcoords="offset points", fontsize=7.3, arrowprops=arrow_kw2)
    ax2.set_xlim(1.75, 4.72)
    ax2.set_ylim(2.95, 4.92)
    ax2.set_xlabel("Judge 1: Gemma-3-12B-IT Overall (1–5)")
    ax2.set_ylabel("Judge 2: Mistral-Small-24B Overall (1–5)")
    ax2.set_title("(b) Cross-Judge & Length-Neutral Rank Consistency (16 Systems)")
    ax2.legend(fontsize=8.0, loc="lower right")
    fig.suptitle("10-Turn Long-Horizon Robustness & Independent 6th-Family Judge Verification (Mistral-Small-24B)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p = FIG_DIR / "fig7_long_horizon_and_judge2.png"
    fig.savefig(p, dpi=240)
    plt.close(fig)
    saved.append(str(p))

    # ------------------------------------------------------------------
    # Fig 8: Dual-Arena Dominance (OOD vs Harsh GLM-4) & Cross-Backbone Generalization (Qwen3 vs Yi-1.5)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.5), dpi=240)
    common_dual = [k for k in ORDERED_OOD if k in ext_harsh and k in ext_ood]
    dual_offsets = {
        "P4_curated_plus_cldwm": (-145, 10),
        "P4_curated_seed42": (-120, -24),
        "P1_curated_sft": (-118, -32),
        "C1_CLS_emnlp26": (-85, 14),
        "C4_TheraMind_www26": (10, 10),
        "M3_v2_seed42": (10, -4),
        "B0_qwen3_base_matched": (14, -18),
        "B0_qwen3_base": (-102, -4),
        "C3_MultiAgentESC_emnlp25": (-115, 14),
        "L2_PsyLLM_8B_tac26": (10, -2),
        "L1_ChairChat_v1_paper312": (-105, -14),
        "L2_SoulChat2_Qwen2_7B": (10, -10),
        "L2_PsycoLLM_14B_aaai25": (10, 2),
        "L1_CPsyCounX_acl24": (10, 4),
    }
    ax1.plot([1.0, 4.7], [1.0, 4.7], "k:", alpha=0.4, label="OOD = Harsh Parity")
    for k in common_dual:
        xo = ext_ood[k]["scores_ci95"]["overall"]["mean"]
        yh = ext_harsh[k]["scores_ci95"]["overall"]["mean"]
        mk = "*" if k.startswith("P4_curated") else "o"
        sz = 200 if mk == "*" else 75
        ax1.scatter(xo, yh, c=_bar_color(k), marker=mk, s=sz, edgecolors="black", linewidths=0.6)
        if k in dual_offsets:
            ax1.annotate(DISPLAY_LABELS[k], (xo, yh), xytext=dual_offsets[k], textcoords="offset points", fontsize=7.4, fontweight=("bold" if k.startswith("P4") else "normal"), arrowprops=arrow_kw2)
    ax1.set_xlim(1.0, 4.78)
    ax1.set_ylim(0.95, 4.68)
    ax1.set_xlabel("Cooperative OOD Arena: InternLM3-8B Overall (1–5 ↑)")
    ax1.set_ylabel("Harsh Stress Arena: GLM-4-9B-0414 Overall (1–5 ↑)")
    ax1.set_title("(a) Dual-Arena Dominance (14 Systems, Zero Trade-Off)")
    ax1.legend(loc="upper left", fontsize=8.2)

    stages = ["Zero-Shot\n(B0)", "Matched Prompt\n(B0_matched)", "Curated SFT\n(P1, 831-char)", "Active Clip-Higher\nRL (P4)"]
    q_keys = ["B0_qwen3_base", "B0_qwen3_base_matched", "P1_curated_sft", "P4_curated_seed42"]
    y_keys = ["B0_yi15_base", "B0_yi15_base_matched", "P1_yi15_curated_sft", "P4_yi15_curated"]
    q_vals = [ext_ood[k]["scores_ci95"]["overall"]["mean"] for k in q_keys]
    q_errs = [[ext_ood[k]["scores_ci95"]["overall"]["mean"] - ext_ood[k]["scores_ci95"]["overall"]["ci95_lo"] for k in q_keys],
              [ext_ood[k]["scores_ci95"]["overall"]["ci95_hi"] - ext_ood[k]["scores_ci95"]["overall"]["mean"] for k in q_keys]]
    y_vals = [ext_yi[k]["scores_ci95"]["overall"]["mean"] for k in y_keys]
    y_errs = [[ext_yi[k]["scores_ci95"]["overall"]["mean"] - ext_yi[k]["scores_ci95"]["overall"]["ci95_lo"] for k in y_keys],
              [ext_yi[k]["scores_ci95"]["overall"]["ci95_hi"] - ext_yi[k]["scores_ci95"]["overall"]["mean"] for k in y_keys]]
    x = np.arange(len(stages))
    w = 0.34
    b1 = ax2.bar(x - w / 2, q_vals, width=w, yerr=q_errs, capsize=3.5, color="#d62728", alpha=0.9, edgecolor="black", linewidth=0.5, label="Qwen3-8B Backbone")
    b2 = ax2.bar(x + w / 2, y_vals, width=w, yerr=y_errs, capsize=3.5, color="#1f77b4", alpha=0.9, edgecolor="black", linewidth=0.5, label="Yi-1.5-9B-Chat Backbone")
    for rect, v, eh in zip(b1, q_vals, q_errs[1]):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + eh + 0.06, f"{v:.2f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#8b0000")
    for rect, v, eh in zip(b2, y_vals, y_errs[1]):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + eh + 0.06, f"{v:.2f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#08306b")
    ax2.set_xticks(x)
    ax2.set_xticklabels(stages, fontsize=8.8)
    ax2.set_ylim(1.0, 5.0)
    ax2.set_ylabel("OOD Overall Clinical Quality (1–5, Bootstrap 95% CI)")
    ax2.set_title("(b) Cross-Backbone Monotonic Generalization (Qwen3-8B vs. Yi-1.5-9B)")
    ax2.legend(loc="upper left", fontsize=8.4)
    fig.suptitle("Dual-Arena Dominance & Cross-Backbone Generalization (Curated Plan B v5)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p = FIG_DIR / "fig8_dual_arena_and_cross_backbone.png"
    fig.savefig(p, dpi=240)
    plt.close(fig)
    saved.append(str(p))

    print(f"[plot_v5_figures] Saved {len(saved)} publication figures -> {FIG_DIR}")
    for s in saved:
        print("  -", s)


if __name__ == "__main__":
    main()
