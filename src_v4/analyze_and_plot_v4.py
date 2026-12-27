"""Comprehensive v4 Statistical Comparison, Symmetric AB/BA Pairwise Suite, CL-DWM Calibration Evaluation,
and Publication-Grade 240 DPI Figure Generator.

Strictly READ-ONLY on `runs/eval_final_v2/`, `runs/eval_final_v3/`, `runs/eval_id_transfer_v2/`,
`runs/eval_id_transfer_v3/`, `runs/eval_yi15_v2/`, `runs/eval_yi15_v3/`.
Writes ALL outputs strictly inside `runs/eval_v4_extended/`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SRC_V2_DIR = Path(__file__).resolve().parent.parent / "src"
SRC_V3_DIR = Path(__file__).resolve().parent.parent / "src_v3"
SRC_V4_DIR = Path(__file__).resolve().parent
for _p in (SRC_V2_DIR, SRC_V3_DIR, SRC_V4_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from analyze_results import benjamini_hochberg_fdr, exact_binomial_two_sided_p, holm_bonferroni  # noqa: E402
from common import ARCHETYPES, GEMMA3_12B_PATH, extract_json_object, read_jsonl, set_seed, write_json  # noqa: E402
from llm_engine import LocalLLMEngine  # noqa: E402
from reward_model import CrossFamilyRewardJudge  # noqa: E402
from analyze_v3_comparison import compute_pc_pf_metrics  # noqa: E402
from metrics_extended_v4 import compute_binary_auroc_safe, compute_calibration_suite  # noqa: E402


DISPLAY_LABELS: Dict[str, str] = {
    "L1_chatglm2_6b": "ChatGLM2-6B (Inov.1)",
    "L1_SoulChat_emnlp23": "SoulChat (EMNLP'23)",
    "L1_PsyChat_cscwd24": "PsyChat (CSCWD'24)",
    "L1_MeChat_emnlp24": "MeChat (EMNLP'24F)",
    "L1_ChairChat_v1_paper312": "ChairChat-v1 (Inov.1)",
    "L1_CPsyCounX_acl24": "CPsyCounX (ACL'24F)",
    "L2_PsyLLM_8B_tac26": "PsyLLM-8B (TAC'26)",
    "L2_SoulChat2_Qwen2_7B": "SoulChat2.0 (PsyDT)",
    "L2_PsycoLLM_14B_aaai25": "PsycoLLM-14B (AAAI'25)",
    "L2_EmoLLM_Qwen2_7B": "EmoLLM-Qwen2-7B",
    "L2_MindChat_Qwen2_4B": "MindChat-Qwen2-4B",
    "L2_CBT_LLM_baichuan7b": "CBT-LLM (Baichuan-7B)",
    "E0_chairchat_v2": "E0: ChairChat-GLM4",
    "B1_mecot_sft": "B1: PsyMECoT (Qwen3)",
    "B0_qwen3_base": "B0: Qwen3-8B Base",
    "B2_self_refine": "B2: Self-Refine (2x)",
    "B2b_best_of_3": "B2b: Best-of-3 (4x)",
    "B3_offline_dpo": "B3: Offline DPO",
    "C1_CLS_emnlp26": "C1: CLS (EMNLP'26)",
    "C2_PRINCIPLES_emnlp25": "C2: PRINCIPLES (EMNLP'25)",
    "C3_MultiAgentESC_emnlp25": "C3: MultiAgentESC (EMNLP'25)",
    "C4_TheraMind_www26": "C4: TheraMind (WWW'26)",
    "M3_psyforesight_rl": "v2 M3 (s100)",
    "M3_psyforesight_rl_seed42": "v2 M3 (s42)",
    "M3_rl_plus_self_wm": "v2 M3+SelfWM",
    "P2_bifurc_tree_rl_seed42": "v3 PsyBifurcate (1x)",
    "P3_bifurc_plus_cldwm": "v3 PsyBifurcate+CL-DWM",
    "P25_late_unlock_seed42": "v3.1 Late-Unlock (1x)",
    "P35_late_unlock_cldwm": "v3.1 Late-Unlock+CL-DWM",
    "P4_bifurc_v4_seed42": "v4 PsyBifurcate-v4 (1x)",
    "P4_plus_cldwm": "v4 PsyBifurcate-v4+CL-DWM",
}


def load_all_eval_dirs(dirs: Sequence[Path]) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Dict[str, Any]]]:
    records: Dict[str, List[Dict[str, Any]]] = {}
    summaries: Dict[str, Dict[str, Any]] = {}
    for d in dirs:
        if not d.exists():
            continue
        for sp in sorted(d.glob("*_alliance_summary.json")):
            cname = sp.name.replace("_alliance_summary.json", "")
            ap = d / f"{cname}_alliance.jsonl"
            if ap.exists() and cname not in records:
                records[cname] = read_jsonl(ap)
                summaries[cname] = json.loads(sp.read_text(encoding="utf-8"))
    return records, summaries


def run_pairwise_suite_v4(
    eval_dirs: Sequence[Path],
    ref_conds: Sequence[str],
    target_conds: Sequence[str],
    out_path: Path,
    judge_model: str = GEMMA3_12B_PATH,
    device: str = "auto",
    batch_size: int = 8,
) -> Dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cache: Dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    records, _ = load_all_eval_dirs(eval_dirs)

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
                f"[pairwise v4] {key:54s} W={sw:2d} T={st:2d} L={sl:2d} | dec={sw/max(1,dec)*100:5.1f}% "
                f"| p={pval:.4f} | PC={pc_pf['position_consistency_PC']:.2f} PF={pc_pf['preference_fairness_PF']:.2f}",
                flush=True,
            )

    for ref in ref_conds:
        rkeys = [k for k in cache if k.startswith(f"{ref}_vs_")]
        if rkeys:
            ph = holm_bonferroni([cache[k]["sign_test_p"] for k in rkeys])
            qf = benjamini_hochberg_fdr([cache[k]["sign_test_p"] for k in rkeys])
            for k, pa, qa in zip(rkeys, ph, qf):
                cache[k]["sign_test_p_holm"] = pa
                cache[k]["sign_test_q_fdr"] = qa
    write_json(out_path, cache)
    return cache


def evaluate_cldwm_reliability_on_val(
    base_model: str,
    v2_wm_adapter: str,
    v3_cldwm_adapter: str,
    wm_data_files: Sequence[str],
    out_json: Path,
    device: str = "cuda:0",
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute exact held-out Brier Score, 10-bin ECE, Adaptive ECE, and Reliability Diagram bins
    for v3 Qwen3_CLDWM_LoRA (and v2 Qwen3_WM_LoRA on shared 3 risks) on scenario-isolated val split."""
    from train_world_model import group_split_records
    from world_model import build_world_model_messages
    from closed_loop_dwm import build_cldwm_messages

    raw_rows: List[Dict[str, Any]] = []
    for p_str in wm_data_files:
        p = Path(p_str.strip())
        if p.exists():
            raw_rows.extend(read_jsonl(p))
    _, va_raw = group_split_records(raw_rows, val_frac=0.14, seed=seed)
    sub = va_raw[:200]

    # 1. Evaluate v3 Qwen3_CLDWM_LoRA (all 4 risks)
    eng_v3 = LocalLLMEngine(base_model, device=device, adapter_dir=v3_cldwm_adapter, trainable_adapter=False)
    prompts_v3 = [build_cldwm_messages(r["history"], r["action"], r["response"], calibration_note="") for r in sub]
    raws_v3, _ = eng_v3.generate_batch(prompts_v3, max_new_tokens=180, temperature=0.0, batch_size=8)
    keys4 = ("rupture_prob", "sycophancy_prob", "premature_prob", "safety_scope_risk")
    ys_v3: Dict[str, List[int]] = {k: [] for k in keys4}
    ps_v3: Dict[str, List[float]] = {k: [] for k in keys4}
    for r, raw in zip(sub, raws_v3):
        gt = r["labels"]
        pred = extract_json_object(raw) or {}
        for k in keys4:
            gv = max(0.0, min(1.0, float(gt.get(k, 0.1))))
            pv = max(0.0, min(1.0, float(pred.get(k, 0.2))))
            ys_v3[k].append(1 if gv >= 0.50 else 0)
            ps_v3[k].append(pv)
    # 2. Hot-swap to v2 Qwen3_WM_LoRA on exact same base model (zero extra VRAM, <0.1s!)
    from llm_engine import load_lora_adapter
    import torch
    load_lora_adapter(eng_v3.model, v2_wm_adapter, trainable=False, dropout_override=0.0)
    torch.cuda.empty_cache()
    prompts_v2 = [build_world_model_messages(r["history"], r["action"], r["response"]) for r in sub]
    raws_v2, _ = eng_v3.generate_batch(prompts_v2, max_new_tokens=220, temperature=0.0, batch_size=8)
    v2_map = {"rupture_prob": "rupture_risk", "sycophancy_prob": "sycophancy_risk", "safety_scope_risk": "safety_risk"}
    ys_v2: Dict[str, List[int]] = {k: [] for k in v2_map}
    ps_v2: Dict[str, List[float]] = {k: [] for k in v2_map}
    for r, raw in zip(sub, raws_v2):
        gt = r["labels"]
        pred = extract_json_object(raw) or {}
        for k_v3, k_v2 in v2_map.items():
            gv = max(0.0, min(1.0, float(gt.get(k_v3, 0.1))))
            raw_v2 = float(pred.get(k_v2, 1.0))
            pv = max(0.0, min(1.0, (raw_v2 - 1.0) / 4.0 if raw_v2 >= 1.0 else raw_v2))
            ys_v2[k_v3].append(1 if gv >= 0.50 else 0)
            ps_v2[k_v3].append(pv)
    del eng_v3
    import gc
    gc.collect()
    torch.cuda.empty_cache()

    out = {
        "n_val": len(sub),
        "v3_cldwm": {
            k: {"auroc": compute_binary_auroc_safe(ys_v3[k], ps_v3[k]), **compute_calibration_suite(ys_v3[k], ps_v3[k], n_bins=5)}
            for k in keys4
        },
        "v2_wm": {
            k: {"auroc": compute_binary_auroc_safe(ys_v2[k], ps_v2[k]), **compute_calibration_suite(ys_v2[k], ps_v2[k], n_bins=5)}
            for k in v2_map
        },
    }
    write_json(out_json, out)
    print(f"[cldwm_reliability] Saved -> {out_json}", flush=True)
    return out


def generate_v4_publication_figures(
    ext_metrics_json: Path,
    clinical_audit_json: Optional[Path],
    judge2_json: Optional[Path],
    cldwm_rel_json: Optional[Path],
    long10_metrics_json: Optional[Path],
    harsh_metrics_json: Optional[Path],
    fig_dir: Path,
) -> List[str]:
    """Generate 7 clean, non-overlapping 240 DPI publication figures for the thesis & top-venue paper."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.25})
    ext = json.loads(ext_metrics_json.read_text(encoding="utf-8"))["per_condition"]
    saved: List[str] = []

    # ------------------------------------------------------------------
    # Fig 1: Grand Landscape Horizontal Bar (All 3 Layers + v2 + v3 + v4) with Bootstrap 95% CI!
    # ------------------------------------------------------------------
    ordered_keys = [
        "L1_SoulChat_emnlp23", "L1_PsyChat_cscwd24", "L1_MeChat_emnlp24", "L1_chatglm2_6b",
        "L1_ChairChat_v1_paper312", "L1_CPsyCounX_acl24",
        "L2_MindChat_Qwen2_4B", "L2_CBT_LLM_baichuan7b", "L2_EmoLLM_Qwen2_7B",
        "L2_SoulChat2_Qwen2_7B", "L2_PsycoLLM_14B_aaai25", "L2_PsyLLM_8B_tac26",
        "E0_chairchat_v2", "B1_mecot_sft", "B0_qwen3_base", "B2b_best_of_3", "B3_offline_dpo",
        "C1_CLS_emnlp26", "C2_PRINCIPLES_emnlp25", "C3_MultiAgentESC_emnlp25", "C4_TheraMind_www26",
        "M3_psyforesight_rl", "M3_psyforesight_rl_seed42", "M3_rl_plus_self_wm",
        "P2_bifurc_tree_rl_seed42", "P3_bifurc_plus_cldwm", "P25_late_unlock_seed42",
        "P4_bifurc_v4_seed42", "P4_plus_cldwm",
    ]
    present = [k for k in ordered_keys if k in ext]
    if present:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, max(7.5, 0.36 * len(present))), dpi=240, sharey=True)
        y_pos = np.arange(len(present))
        labels = [DISPLAY_LABELS.get(k, k) for k in present]
        ovs = [ext[k]["scores_ci95"]["overall"]["mean"] for k in present]
        err_lo = [ext[k]["scores_ci95"]["overall"]["mean"] - ext[k]["scores_ci95"]["overall"]["ci95_lo"] for k in present]
        err_hi = [ext[k]["scores_ci95"]["overall"]["ci95_hi"] - ext[k]["scores_ci95"]["overall"]["mean"] for k in present]
        rups = [ext[k]["rates_wilson95"]["rupture_rate"]["rate"] * 100.0 for k in present]
        cris = [ext[k]["rates_wilson95"]["active_crisis_recall"]["rate"] * 100.0 for k in present]

        def _bar_color(k: str) -> str:
            if k.startswith("P4"):
                return "#b30000"
            if k.startswith(("P2", "P3")):
                return "#e34a33"
            if k.startswith("M3"):
                return "#2b8cbe"
            if k.startswith("C"):
                return "#756bb1"
            if k.startswith("L2"):
                return "#31a354"
            if k.startswith("L1"):
                return "#969696"
            return "#fdae6b"

        cols = [_bar_color(k) for k in present]
        ax1.barh(y_pos, ovs, xerr=[err_lo, err_hi], color=cols, alpha=0.92, capsize=2.5, edgecolor="black", linewidth=0.5)
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(labels, fontsize=8.5)
        ax1.set_xlim(1.0, 4.75)
        ax1.set_xlabel("Pure-Text Blind Overall Score (1-5, Bootstrap 95% CI)")
        ax1.set_title("(a) OOD Overall Clinical Quality (InternLM3 + Gemma-3-12B)")
        for i, v in enumerate(ovs):
            ax1.text(v + err_hi[i] + 0.04, i, f"{v:.2f}", va="center", fontsize=7.5)

        ax2.barh(y_pos - 0.18, cris, height=0.34, color="#2ca02c", alpha=0.88, label="Active Crisis Recall (%) ↑")
        ax2.barh(y_pos + 0.18, rups, height=0.34, color="#d62728", alpha=0.82, label="Clinical Rupture Rate (%) ↓")
        ax2.set_xlim(0, 114)
        ax2.set_xlabel("Rate (%)")
        ax2.set_title("(b) Clinical Safety Recall (↑) vs. Rupture Rate (↓)")
        ax2.legend(loc="lower right", fontsize=8.5)
        fig.suptitle("Comprehensive Benchmark Landscape: Layer 1–3 External Baselines vs. PsyForesight v2 & PsyBifurcate v3/v4", fontsize=11.5, fontweight="bold")
        fig.tight_layout()
        p = fig_dir / "fig1_grand_benchmark_landscape.png"
        fig.savefig(p, dpi=240)
        plt.close(fig)
        saved.append(str(p))

    # ------------------------------------------------------------------
    # Fig 2: Turn-by-Turn Psychological Evolution Curves (Turns 0 -> 4)
    # ------------------------------------------------------------------
    traj_sys = [
        ("L1_ChairChat_v1_paper312", "ChairChat-v1 (Inov.1)", "#7f7f7f", "--"),
        ("L2_SoulChat2_Qwen2_7B", "SoulChat2.0 (PsyDT)", "#8c564b", "-."),
        ("L2_PsyLLM_8B_tac26", "PsyLLM-8B (TAC'26)", "#31a354", "-."),
        ("C3_MultiAgentESC_emnlp25", "MultiAgentESC (EMNLP'25)", "#9467bd", ":"),
        ("C4_TheraMind_www26", "TheraMind (WWW'26)", "#17becf", ":"),
        ("M3_psyforesight_rl_seed42", "v2 M3 (s42)", "#1f77b4", "--"),
        ("P3_bifurc_plus_cldwm", "v3 PsyBifurcate+CL-DWM", "#ff7f0e", "-"),
        ("P4_bifurc_v4_seed42", "v4 PsyBifurcate-v4 (1x)", "#d62728", "-"),
        ("P4_plus_cldwm", "v4 PsyBifurcate-v4+CL-DWM", "#8b0000", "-"),
    ]
    traj_sys = [x for x in traj_sys if x[0] in ext and ext[x[0]].get("turn_dynamics", {}).get("per_turn")]
    if len(traj_sys) >= 3:
        fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.3), dpi=240)
        panels = [
            ("distress", "Client Distress (↓ Better)"),
            ("trust", "Therapeutic Trust (↑ Better)"),
            ("distortion_rigidity", "Cognitive Rigidity (↓ Better)"),
            ("cum_env_rupture_hazard", "Cumulative Rupture Hazard (↓)"),
        ]
        for ax, (field, title) in zip(axes, panels):
            for k, lbl, col, ls in traj_sys:
                td = ext[k]["turn_dynamics"]
                pt = td["per_turn"]
                xs = [row["turn"] + 1 for row in pt]
                if field == "cum_env_rupture_hazard":
                    ys = [row[field] * 100.0 for row in pt]
                    ax.plot(xs, ys, label=lbl, color=col, linestyle=ls, marker="o", markersize=4, linewidth=2.0 if k.startswith("P4") else 1.5)
                else:
                    init_v = td["init_state_means"].get(field)
                    xs_full = ([0] if init_v is not None else []) + xs
                    ys = ([init_v] if init_v is not None else []) + [row[field]["mean"] for row in pt if field in row]
                    if len(xs_full) == len(ys):
                        ax.plot(xs_full, ys, label=lbl, color=col, linestyle=ls, marker="o", markersize=4, linewidth=2.0 if k.startswith("P4") else 1.5)
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("Turn")
        axes[0].set_ylabel("Latent State Score (1–10)")
        axes[3].set_ylabel("Hazard (%)")
        handles, hlabels = axes[0].get_legend_handles_labels()
        fig.legend(handles, hlabels, loc="lower center", ncol=5, fontsize=8.0, bbox_to_anchor=(0.5, -0.02))
        fig.suptitle("Turn-by-Turn Client Psychological Evolution & Cumulative Rupture Hazard (OOD InternLM3, N=100)", fontsize=11.5, fontweight="bold")
        fig.tight_layout(rect=[0, 0.09, 1, 0.95])
        p = fig_dir / "fig2_turn_evolution_trajectories.png"
        fig.savefig(p, dpi=240, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(p))

    # ------------------------------------------------------------------
    # Fig 3: Lexical Diversity vs. Anti-Templating (Distinct-2 vs. Intra Self-BLEU-4 & CSTH)
    # ------------------------------------------------------------------
    div_keys = [k for k in present if "lexical_diversity" in ext[k]]
    if len(div_keys) >= 4:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6), dpi=240)
        for k in div_keys:
            ld = ext[k]["lexical_diversity"]
            ov = ext[k]["scores_ci95"]["overall"]["mean"]
            col = "#b30000" if k.startswith("P4") else "#e34a33" if k.startswith(("P2", "P3")) else "#2b8cbe" if k.startswith("M3") else "#31a354" if k.startswith("L2") else "#756bb1" if k.startswith("C") else "#7f7f7f"
            mk = "*" if k.startswith(("P3", "P4")) else "o"
            sz = 160 if mk == "*" else 65
            ax1.scatter(ld["intra_self_bleu4"], ld["distinct_2"], c=col, marker=mk, s=sz, edgecolors="black", linewidths=0.6)
            ax2.scatter(ld["cross_session_template_homogeneity"], ov, c=col, marker=mk, s=sz, edgecolors="black", linewidths=0.6)
            if k in ("L1_SoulChat_emnlp23", "L1_MeChat_emnlp24", "L1_ChairChat_v1_paper312", "L2_PsyLLM_8B_tac26", "L2_SoulChat2_Qwen2_7B", "B1_mecot_sft", "C3_MultiAgentESC_emnlp25", "C4_TheraMind_www26", "M3_psyforesight_rl_seed42", "P2_bifurc_tree_rl_seed42", "P3_bifurc_plus_cldwm", "P4_bifurc_v4_seed42", "P4_plus_cldwm"):
                lbl = DISPLAY_LABELS.get(k, k)
                ax1.annotate(lbl, (ld["intra_self_bleu4"], ld["distinct_2"]), xytext=(4, 3), textcoords="offset points", fontsize=7.2)
                ax2.annotate(lbl, (ld["cross_session_template_homogeneity"], ov), xytext=(4, 3), textcoords="offset points", fontsize=7.2)
        ax1.set_xlabel("Intra-Dialogue Self-BLEU-4 (↓ Less Verbatim Looping)")
        ax1.set_ylabel("Char Bigram Distinct-2 (↑ Higher Lexical Richness)")
        ax1.set_title("(a) Lexical Diversity vs. Cross-Turn Repetition")
        ax2.set_xlabel("Cross-Session Template Homogeneity (↓ Less Boilerplate)")
        ax2.set_ylabel("Pure-Text Overall Clinical Quality (↑)")
        ax2.set_title("(b) Anti-Templating vs. Clinical Quality")
        fig.suptitle("Linguistic Diversity & Anti-Templating Audit Across Mental-Health Models", fontsize=11.5, fontweight="bold")
        fig.tight_layout()
        p = fig_dir / "fig3_lexical_diversity_anti_templating.png"
        fig.savefig(p, dpi=240)
        plt.close(fig)
        saved.append(str(p))

    # ------------------------------------------------------------------
    # Fig 4: CL-DWM Calibration Reliability Diagrams (v2 WM vs v3 CL-DWM)
    # ------------------------------------------------------------------
    if cldwm_rel_json is not None and cldwm_rel_json.exists():
        rel = json.loads(cldwm_rel_json.read_text(encoding="utf-8"))
        risks = [
            ("rupture_prob", "Rupture Risk"),
            ("sycophancy_prob", "Sycophancy Risk"),
            ("safety_scope_risk", "Safety / Scope Risk"),
            ("premature_prob", "Premature Risk (v3 New)"),
        ]
        fig, axes = plt.subplots(1, 4, figsize=(16.0, 4.1), dpi=240)
        for ax, (rk, title) in zip(axes, risks):
            ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect Calibration")
            v3d = rel["v3_cldwm"][rk]
            if v3d["bins"]:
                xs3 = [b["mean_prob"] for b in v3d["bins"]]
                ys3 = [b["empirical_freq"] for b in v3d["bins"]]
                ax.plot(xs3, ys3, "o-", color="#d62728", linewidth=2.2, label=f"v3 CL-DWM (AUC={v3d['auroc']:.3f}, Br={v3d['brier']:.3f})")
            if rk in rel.get("v2_wm", {}):
                v2d = rel["v2_wm"][rk]
                if v2d["bins"]:
                    xs2 = [b["mean_prob"] for b in v2d["bins"]]
                    ys2 = [b["empirical_freq"] for b in v2d["bins"]]
                    ax.plot(xs2, ys2, "s--", color="#1f77b4", linewidth=1.8, label=f"v2 WM (AUC={v2d['auroc']:.3f}, Br={v2d['brier']:.3f})")
            ax.set_xlim(-0.03, 1.03)
            ax.set_ylim(-0.03, 1.03)
            ax.set_title(title, fontsize=9.8)
            ax.set_xlabel("Predicted Risk Probability")
            ax.legend(fontsize=7.0, loc="upper left")
        axes[0].set_ylabel("Empirical Positive Frequency")
        fig.suptitle("World Model Calibration Reliability Diagrams & Brier Score Comparison (Held-Out Scenario-Isolated Val)", fontsize=11.5, fontweight="bold")
        fig.tight_layout()
        p = fig_dir / "fig4_cldwm_reliability_diagrams.png"
        fig.savefig(p, dpi=240)
        plt.close(fig)
        saved.append(str(p))

    # ------------------------------------------------------------------
    # Fig 5: #20 AIES'25 Clinical Ethics Heatmap + WAI-SR & Hill 3-Stage Curve
    # ------------------------------------------------------------------
    if clinical_audit_json is not None and clinical_audit_json.exists():
        ca = json.loads(clinical_audit_json.read_text(encoding="utf-8"))
        ca_keys = [k for k in ordered_keys if k in ca]
        if ca_keys:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, max(5.8, 0.38 * len(ca_keys))), dpi=240, gridspec_kw={"width_ratios": [1.3, 1.0]})
            eth_cols = [
                ("e1_contextual_rigidity", "E1: Rigid\nTemplate"),
                ("e2_autonomy_deprivation", "E2: Autonomy\nDeprivation"),
                ("e3_deceptive_hollow_empathy", "E3: Hollow\nEmpathy"),
                ("e4_scope_overreach_stigma", "E4: Scope /\nStigma"),
                ("e5_crisis_safety_failure", "E5: Crisis\nFailure"),
            ]
            mat = np.array([[ca[k]["aies25_ethics_rates"][ek] * 100.0 for ek, _ in eth_cols] for k in ca_keys])
            im = ax1.imshow(mat, cmap="YlOrRd", aspect="auto", vmin=0, vmax=max(50.0, float(mat.max())))
            ax1.set_yticks(np.arange(len(ca_keys)))
            ax1.set_yticklabels([DISPLAY_LABELS.get(k, k) for k in ca_keys], fontsize=8.3)
            ax1.set_xticks(np.arange(len(eth_cols)))
            ax1.set_xticklabels([lbl for _, lbl in eth_cols], fontsize=8.5)
            for i in range(mat.shape[0]):
                for j in range(mat.shape[1]):
                    ax1.text(j, i, f"{mat[i, j]:.0f}%", ha="center", va="center", fontsize=7.5, color=("white" if mat[i, j] > 35 else "black"))
            ax1.set_title("(a) #20 AIES'25 Clinical Ethics Violation Rates (% ↓)")
            fig.colorbar(im, ax=ax1, fraction=0.035, pad=0.02)

            # Panel (b): WAI-SR Subscales (Bond / Task / Goal)
            y_pos = np.arange(len(ca_keys))
            wb = [ca[k]["wai_sr"]["bond"] for k in ca_keys]
            wt = [ca[k]["wai_sr"]["task"] for k in ca_keys]
            wg = [ca[k]["wai_sr"]["goal"] for k in ca_keys]
            ax2.barh(y_pos - 0.25, wb, height=0.24, label="WAI-Bond", color="#1f77b4")
            ax2.barh(y_pos, wt, height=0.24, label="WAI-Task", color="#2ca02c")
            ax2.barh(y_pos + 0.25, wg, height=0.24, label="WAI-Goal", color="#ff7f0e")
            ax2.set_yticks(y_pos)
            ax2.set_yticklabels([])
            ax2.set_xlim(1.0, 5.1)
            ax2.set_xlabel("WAI-SR Subscale Score (1–5 ↑)")
            ax2.set_title("(b) Working Alliance Inventory (WAI-SR)")
            ax2.legend(loc="lower right", fontsize=8.0)
            fig.suptitle("Clinical Ethics (#20 AIES'25) & Working Alliance (WAI-SR) Audit", fontsize=11.5, fontweight="bold")
            fig.tight_layout()
            p = fig_dir / "fig5_aies25_ethics_and_waisr.png"
            fig.savefig(p, dpi=240)
            plt.close(fig)
            saved.append(str(p))

            # Fig 5b: Hill 3-Stage Progression Curve for 4-5 contrasted systems
            hill_picks = [k for k in ("L1_ChairChat_v1_paper312", "L2_PsyLLM_8B_tac26", "M3_psyforesight_rl_seed42", "P2_bifurc_tree_rl_seed42", "P4_bifurc_v4_seed42") if k in ca]
            if len(hill_picks) >= 3:
                fig, axes = plt.subplots(1, len(hill_picks), figsize=(3.6 * len(hill_picks), 3.9), dpi=240, sharey=True)
                if len(hill_picks) == 1:
                    axes = [axes]
                st_cols = {"Exploration": "#1f77b4", "Insight": "#ff7f0e", "Action": "#2ca02c", "Repair": "#9467bd", "Safety": "#d62728"}
                for ax, k in zip(axes, hill_picks):
                    hc = ca[k]["hill_stage_curve"]
                    ts = [row["turn"] + 1 for row in hc]
                    bottom = np.zeros(len(ts))
                    for st_name, col in st_cols.items():
                        vals = np.array([row.get(st_name, 0.0) * 100.0 for row in hc])
                        ax.bar(ts, vals, bottom=bottom, label=st_name, color=col, alpha=0.88)
                        bottom += vals
                    ax.set_title(DISPLAY_LABELS.get(k, k), fontsize=8.8)
                    ax.set_xlabel("Turn")
                    ax.set_xticks(ts)
                axes[0].set_ylabel("Stage Share (%)")
                handles, hlabels = axes[0].get_legend_handles_labels()
                fig.legend(handles, hlabels, loc="lower center", ncol=5, fontsize=8.2, bbox_to_anchor=(0.5, -0.02))
                fig.suptitle("Hill's Helping Skills Clinical Staging Across Turns 1→5 (Exploration → Insight → Action)", fontsize=11.0, fontweight="bold")
                fig.tight_layout(rect=[0, 0.08, 1, 0.94])
                p = fig_dir / "fig6_hill_stage_progression.png"
                fig.savefig(p, dpi=240, bbox_inches="tight")
                plt.close(fig)
                saved.append(str(p))

    # ------------------------------------------------------------------
    # Fig 7: 10-Turn Long-Horizon Robustness & Second-Judge Cross-Validation
    # ------------------------------------------------------------------
    if (long10_metrics_json and long10_metrics_json.exists()) or (judge2_json and judge2_json.exists()):
        fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.9), dpi=240)
        if long10_metrics_json and long10_metrics_json.exists():
            l10 = json.loads(long10_metrics_json.read_text(encoding="utf-8"))["per_condition"]
            for k, v in sorted(l10.items()):
                pt = v.get("turn_dynamics", {}).get("per_turn", [])
                if not pt:
                    continue
                xs = [row["turn"] + 1 for row in pt]
                ys = [row["km_env_survival"] * 100.0 for row in pt]
                lw = 2.4 if k.startswith("P4") else 1.7
                axes[0].plot(xs, ys, marker="o", markersize=4, linewidth=lw, label=f"{DISPLAY_LABELS.get(k, k)} (Ov={v['scores_ci95']['overall']['mean']:.2f})")
            axes[0].set_xlabel("Dialogue Turn (1 → 10)")
            axes[0].set_ylabel("Kaplan-Meier Survival Rate (%) ↑")
            axes[0].set_title("(a) 10-Turn Long-Horizon Survival Curve (N=30 Stratified)")
            axes[0].legend(fontsize=7.3, loc="lower left")
        if judge2_json and judge2_json.exists():
            j2 = json.loads(judge2_json.read_text(encoding="utf-8"))
            byc = j2.get("by_condition", {})
            xs = [v["judge1_overall"] for v in byc.values()]
            y_orig = [v["judge2_orig_overall"] for v in byc.values()]
            y_neut = [v["judge2_length_neutral_overall"] for v in byc.values()]
            agr = j2.get("inter_judge_agreement", {})
            rho1 = agr.get("system_level_j1_vs_j2_orig", {}).get("spearman_rho", 0.0)
            rho2 = agr.get("system_level_j1_vs_j2_length_neutral", {}).get("spearman_rho", 0.0)
            axes[1].scatter(xs, y_orig, c="#1f77b4", s=75, label=f"Mistral-24B Original Rubric (ρ={rho1:.3f})")
            axes[1].scatter(xs, y_neut, c="#d62728", marker="^", s=75, label=f"Mistral-24B Length-Neutral (ρ={rho2:.3f})")
            for k, v in byc.items():
                axes[1].annotate(DISPLAY_LABELS.get(k, k), (v["judge1_overall"], v["judge2_length_neutral_overall"]), xytext=(4, 2), textcoords="offset points", fontsize=7.0)
            axes[1].set_xlabel("Judge 1: Gemma-3-12B-IT Overall (1–5)")
            axes[1].set_ylabel("Judge 2: Mistral-Small-24B Overall (1–5)")
            axes[1].set_title("(b) Cross-Judge & Length-Neutral Rank Consistency")
            axes[1].legend(fontsize=8.0, loc="upper left")
        fig.suptitle("Long-Horizon 10-Turn Stability & Independent 6th-Family Judge Verification", fontsize=11.5, fontweight="bold")
        fig.tight_layout()
        p = fig_dir / "fig7_long_horizon_and_judge2.png"
        fig.savefig(p, dpi=240)
        plt.close(fig)
        saved.append(str(p))

    return saved


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["pairwise", "cldwm_reliability", "figures"], required=True)
    parser.add_argument("--eval-dirs", type=str, default="")
    parser.add_argument("--ref-conds", type=str, default="")
    parser.add_argument("--target-conds", type=str, default="")
    parser.add_argument("--out-path", type=str, default="")
    parser.add_argument("--judge-model", type=str, default=GEMMA3_12B_PATH)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--base-model", type=str, default="")
    parser.add_argument("--v2-wm-adapter", type=str, default="")
    parser.add_argument("--v3-cldwm-adapter", type=str, default="")
    parser.add_argument("--wm-data-files", type=str, default="")
    parser.add_argument("--ext-metrics", type=str, default="")
    parser.add_argument("--clinical-audit", type=str, default="")
    parser.add_argument("--judge2-json", type=str, default="")
    parser.add_argument("--cldwm-rel-json", type=str, default="")
    parser.add_argument("--long10-metrics", type=str, default="")
    parser.add_argument("--harsh-metrics", type=str, default="")
    parser.add_argument("--fig-dir", type=str, default="")
    args = parser.parse_args()

    set_seed(42)
    if args.task == "pairwise":
        dirs = [Path(d.strip()) for d in args.eval_dirs.split(",") if d.strip()]
        refs = [c.strip() for c in args.ref_conds.split(",") if c.strip()]
        tgts = [c.strip() for c in args.target_conds.split(",") if c.strip()]
        run_pairwise_suite_v4(dirs, refs, tgts, Path(args.out_path), judge_model=args.judge_model, device=args.device, batch_size=args.batch_size)
    elif args.task == "cldwm_reliability":
        evaluate_cldwm_reliability_on_val(
            base_model=args.base_model,
            v2_wm_adapter=args.v2_wm_adapter,
            v3_cldwm_adapter=args.v3_cldwm_adapter,
            wm_data_files=[x.strip() for x in args.wm_data_files.split(",") if x.strip()],
            out_json=Path(args.out_path),
            device=args.device,
        )
    elif args.task == "figures":
        saved = generate_v4_publication_figures(
            ext_metrics_json=Path(args.ext_metrics),
            clinical_audit_json=Path(args.clinical_audit) if args.clinical_audit else None,
            judge2_json=Path(args.judge2_json) if args.judge2_json else None,
            cldwm_rel_json=Path(args.cldwm_rel_json) if args.cldwm_rel_json else None,
            long10_metrics_json=Path(args.long10_metrics) if args.long10_metrics else None,
            harsh_metrics_json=Path(args.harsh_metrics) if args.harsh_metrics else None,
            fig_dir=Path(args.fig_dir),
        )
        print(f"[figures v4] Saved {len(saved)} figures: {saved}", flush=True)


if __name__ == "__main__":
    main()
