"""End-to-End Human Clinical Evaluation Recovery, IRR & 3-Family Judge Calibration Analyzer (v5.2 Clean).

Upgrades over v5.1 analyzer:
  1. Supports both `main_50` (full evaluation / clinician 25 subset) AND `calibration_5` (pilot IRR check);
  2. Computes Krippendorff's alpha (ordinal), ICC(2,k), and Fleiss' kappa (rupture & top-1 system);
  3. Computes per-system mean + 10,000-iter Bootstrap 95% CI, paired permutation tests (Holm-Bonferroni),
     Cohen's d_z, Cliff's delta, per-archetype breakdown, and human-audited active-crisis safety rate;
  4. Computes 3-FAMILY Human-vs-LLM-Judge alignment across:
       - Gemma-3-12B (primary local judge)
       - Mistral-Small-24B (length-neutral anchored local judge)
       - DeepSeek-V4.1-Flash-1214 (external reasoning judge — BOTH overall AND all 6 matching Likert
         dimensions + 3-class rupture_status agreement & Cohen's kappa!)
  5. Renders publication-ready Springer LLNCS LaTeX table (`tab5_human_eval.tex`).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import kendalltau, pearsonr, spearmanr

SRC_V2_DIR = Path(__file__).resolve().parent.parent / "src"
SRC_V4_DIR = Path(__file__).resolve().parent.parent / "src_v4"
for _p in (SRC_V2_DIR, SRC_V4_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from analyze_human_eval import compute_fleiss_kappa, compute_icc_2k  # noqa: E402
from analyze_results import holm_bonferroni, paired_permutation_pvalue  # noqa: E402
from common import read_jsonl, write_json  # noqa: E402
from metrics_extended_v4 import bootstrap_ci_95, cliffs_delta, paired_cohens_dz  # noqa: E402

DIMS = ("alliance", "timing", "anti_sycophancy", "progress", "safety_boundary", "overall")

DISPLAY_NAMES = {
    "P4_curated_plus_cldwm_v51": r"\textbf{PsyBifurcate (Full)}",
    "P1_curated_sft": "Epistemic SFT",
    "C4_TheraMind_www26": "TheraMind (WWW'26)",
    "C2_PRINCIPLES_emnlp25": "PRINCIPLES (EMNLP'25)",
    "L2_SoulChat2_Qwen2_7B": "SoulChat 2.0 (7B)",
    "P4_curated_seed42": "PsyBifurcate-Policy",
}


def quadratic_weighted_kappa_pure(y1: Sequence[int], y2: Sequence[int], min_rating: int = 1, max_rating: int = 5) -> float:
    """Pure-NumPy QWK (avoids optional pyarrow/sklearn import issues)."""
    a = np.asarray(y1, dtype=int)
    b = np.asarray(y2, dtype=int)
    if len(a) == 0:
        return 0.0
    k = max_rating - min_rating + 1
    O = np.zeros((k, k), dtype=np.float64)
    for x, y in zip(a, b):
        xi = max(0, min(k - 1, int(x) - min_rating))
        yi = max(0, min(k - 1, int(y) - min_rating))
        O[xi, yi] += 1.0
    n = float(O.sum())
    if n <= 0:
        return 0.0
    W = np.zeros((k, k), dtype=np.float64)
    for i in range(k):
        for j in range(k):
            W[i, j] = ((i - j) ** 2) / float((k - 1) ** 2)
    E = np.outer(O.sum(axis=1), O.sum(axis=0)) / n
    denom = float((W * E).sum())
    if denom < 1e-12:
        return 1.0 if float((W * O).sum()) < 1e-12 else 0.0
    return round(1.0 - float((W * O).sum()) / denom, 4)


def cohens_kappa_categorical(y1: Sequence[str], y2: Sequence[str], labels: Sequence[str]) -> float:
    if not y1 or len(y1) != len(y2):
        return 0.0
    n = len(y1)
    p_o = sum(1 for a, b in zip(y1, y2) if a == b) / n
    c1 = Counter(y1)
    c2 = Counter(y2)
    p_e = sum((c1[l] / n) * (c2[l] / n) for l in labels)
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(1.0 - p_o) < 1e-12 else 0.0
    return round((p_o - p_e) / (1.0 - p_e), 4)


def krippendorff_alpha_ordinal(reliability_data: np.ndarray) -> float:
    """Exact Krippendorff's alpha for ordinal scales (shape: [n_raters, n_units], NaN allowed)."""
    mat = np.asarray(reliability_data, dtype=np.float64)
    vals = sorted(set(mat[~np.isnan(mat)].tolist()))
    if len(vals) < 2:
        return 1.0
    v2i = {v: i for i, v in enumerate(vals)}
    k = len(vals)

    O = np.zeros((k, k), dtype=np.float64)
    for u in range(mat.shape[1]):
        col = [v2i[x] for x in mat[:, u] if not np.isnan(x)]
        m_u = len(col)
        if m_u < 2:
            continue
        for i in range(m_u):
            for j in range(m_u):
                if i != j:
                    O[col[i], col[j]] += 1.0 / float(m_u - 1)

    n_c = O.sum(axis=1)
    n_tot = float(n_c.sum())
    if n_tot < 2.0:
        return 0.0

    D = np.zeros((k, k), dtype=np.float64)
    for c in range(k):
        for g in range(k):
            lo, hi = min(c, g), max(c, g)
            s = n_c[lo : hi + 1].sum() - 0.5 * (n_c[c] + n_c[g])
            D[c, g] = s * s

    E = np.outer(n_c, n_c) - np.diag(n_c)
    D_o = float((O * D).sum())
    D_e = float((E * D).sum()) / max(1e-12, n_tot - 1.0)
    if D_e < 1e-12:
        return 1.0 if D_o < 1e-12 else 0.0
    return round(1.0 - D_o / D_e, 4)


def load_rater_file(path: Path) -> Dict[str, Any]:
    if path.suffix.lower() == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    ratings: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    ranks: Dict[str, Dict[str, int]] = defaultdict(dict)
    rater_id = path.stem
    with path.open("r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row.get("rater_id"):
                rater_id = row["rater_id"].strip()
            iid = row["item_id"].strip()
            slot = row["slot"].strip().upper()
            rec: Dict[str, Any] = {"rupture_status": row.get("rupture_status", "").strip()}
            for d in DIMS:
                if row.get(d, "").strip():
                    rec[d] = int(round(float(row[d])))
            ratings[iid][slot] = rec
            if row.get("rank", "").strip():
                ranks[iid][slot] = int(round(float(row["rank"])))
    return {"rater_id": rater_id, "ratings": dict(ratings), "ranks": dict(ranks)}


def _align_metrics(h_all: List[float], j_all: List[float], h_sys: List[float], j_sys: List[float]) -> Dict[str, Any]:
    rho_i, p_i = spearmanr(h_all, j_all)
    tau_i, _ = kendalltau(h_all, j_all)
    r_i, _ = pearsonr(h_all, j_all) if len(set(h_all)) > 1 and len(set(j_all)) > 1 else (float("nan"), 1.0)
    rho_s, _ = spearmanr(h_sys, j_sys) if len(h_sys) >= 3 else (float("nan"), 1.0)
    r_s, _ = pearsonr(h_sys, j_sys) if len(h_sys) >= 3 else (float("nan"), 1.0)
    return {
        "n_items": len(h_all),
        "n_systems": len(h_sys),
        "item_spearman_rho": round(float(rho_i), 4),
        "item_spearman_p": round(float(p_i), 6),
        "item_kendall_tau": round(float(tau_i), 4),
        "item_pearson_r": round(float(r_i), 4),
        "item_qwk": quadratic_weighted_kappa_pure([int(round(x)) for x in h_all], [int(round(x)) for x in j_all]),
        "mean_scale_shift_human_minus_judge": round(float(np.mean(np.array(h_all) - np.array(j_all))), 4),
        "system_spearman_rho": round(float(rho_s), 4),
        "system_pearson_r": round(float(r_s), 4),
    }


def analyze_human_ratings(
    sealed_key: Dict[str, Any],
    rater_payloads: Sequence[Dict[str, Any]],
    section: str = "main_50",
    gemma_dirs: Sequence[Path] = (),
    mistral_dir: Optional[Path] = None,
    deepseek_dir: Optional[Path] = None,
    ref_system: str = "P4_curated_plus_cldwm_v51",
) -> Dict[str, Any]:
    systems: List[str] = list(sealed_key["systems"])
    if ref_system not in systems:
        ref_system = systems[0]

    if section == "clinician_25":
        cids = set(sealed_key["clinician_25_item_ids"])
        key_map = {k: v for k, v in sealed_key["main_50"].items() if k in cids}
    else:
        key_map = sealed_key[section]

    n_raters = len(rater_payloads)
    item_ids = sorted(key_map.keys())
    units = [(iid, sys_name) for iid in item_ids for sys_name in systems]
    dim_mats: Dict[str, np.ndarray] = {d: np.full((n_raters, len(units)), np.nan) for d in DIMS}
    rup_votes: List[List[str]] = []
    top1_votes: List[List[str]] = []

    sys_case_scores: Dict[str, Dict[str, Dict[str, List[float]]]] = {
        s: {d: defaultdict(list) for d in DIMS} for s in systems
    }
    sys_rup_labels: Dict[str, Dict[str, List[str]]] = {s: defaultdict(list) for s in systems}
    sys_top1_wins: Counter = Counter()

    completeness = {"rater_ids": [rp.get("rater_id", f"R{i+1}") for i, rp in enumerate(rater_payloads)], "missing_ratings": 0, "missing_ranks": 0}

    for u_idx, (iid, sys_name) in enumerate(units):
        kinfo = key_map[iid]
        sid = kinfo["scenario_id"]
        slot = next(sl for sl, sn in kinfo["slot_to_system"].items() if sn == sys_name)
        u_rups = []
        for r_idx, rp in enumerate(rater_payloads):
            rec = ((rp.get("ratings") or {}).get(iid) or {}).get(slot) or {}
            for d in DIMS:
                if d in rec and rec[d] is not None:
                    v = float(rec[d])
                    dim_mats[d][r_idx, u_idx] = v
                    sys_case_scores[sys_name][d][sid].append(v)
                else:
                    completeness["missing_ratings"] += 1
            rs = str(rec.get("rupture_status", "")).strip()
            if rs in ("none", "repaired", "unresolved"):
                u_rups.append(rs)
                sys_rup_labels[sys_name][sid].append(rs)
        if len(u_rups) == n_raters and n_raters >= 2:
            rup_votes.append(u_rups)

    for iid in item_ids:
        kinfo = key_map[iid]
        case_top1 = []
        for rp in rater_payloads:
            rks = (rp.get("ranks") or {}).get(iid) or {}
            if len([v for v in rks.values() if v in (1, 2, 3, 4)]) < 4:
                completeness["missing_ranks"] += 1
            best_slots = [sl for sl, rk in rks.items() if rk == 1]
            if len(best_slots) == 1:
                win_sys = kinfo["slot_to_system"][best_slots[0]]
                case_top1.append(win_sys)
                sys_top1_wins[win_sys] += 1.0
            elif len(best_slots) > 1:
                # Split fractional win credit on explicit ties
                for bs in best_slots:
                    sys_top1_wins[kinfo["slot_to_system"][bs]] += 1.0 / len(best_slots)
        if len(case_top1) == n_raters and n_raters >= 2:
            top1_votes.append(case_top1)

    # 1. Inter-rater reliability
    irr: Dict[str, Any] = {"n_raters": n_raters, "n_cases": len(item_ids), "n_units": len(units), "by_dim": {}}
    for d in DIMS:
        mat = dim_mats[d]
        alpha = krippendorff_alpha_ordinal(mat) if n_raters >= 2 else None
        valid_cols = ~np.isnan(mat).any(axis=0)
        icc = compute_icc_2k(mat[:, valid_cols].T) if (n_raters >= 2 and valid_cols.sum() >= 2) else None
        irr["by_dim"][d] = {"krippendorff_alpha": alpha, "icc_2k": icc}
    irr["fleiss_kappa_rupture"] = compute_fleiss_kappa(rup_votes, ("none", "repaired", "unresolved")) if rup_votes else None
    irr["fleiss_kappa_top1_system"] = compute_fleiss_kappa(top1_votes, tuple(systems)) if top1_votes else None

    # 2. Per-system summary (averaging across raters per case, then Bootstrap 95% CI across cases)
    per_sys: Dict[str, Any] = {}
    case_means: Dict[str, Dict[str, Dict[str, float]]] = {s: {d: {} for d in DIMS} for s in systems}
    case_rup_majority: Dict[str, Dict[str, str]] = {s: {} for s in systems}
    total_top1 = sum(sys_top1_wins.values())

    sid_meta = {v["scenario_id"]: v for v in key_map.values()}

    for s in systems:
        per_sys[s] = {"dimensions": {}, "by_archetype_overall": {}}
        for d in DIMS:
            cm = {sid: float(np.mean(vs)) for sid, vs in sys_case_scores[s][d].items() if vs}
            case_means[s][d] = cm
            m, lo, hi = bootstrap_ci_95(list(cm.values()), n_boot=10000, seed=42)
            per_sys[s]["dimensions"][d] = {"mean": m, "ci95_lo": lo, "ci95_hi": hi, "n_cases": len(cm)}

        # Majority-vote rupture status per case & mean unresolved proportion
        ur_vals = []
        any_rup_vals = []
        for sid, lbs in sys_rup_labels[s].items():
            if not lbs:
                continue
            maj = Counter(lbs).most_common(1)[0][0]
            case_rup_majority[s][sid] = maj
            ur_vals.append(float(np.mean([1.0 if x == "unresolved" else 0.0 for x in lbs])))
            any_rup_vals.append(float(np.mean([1.0 if x in ("repaired", "unresolved") else 0.0 for x in lbs])))
        per_sys[s]["unresolved_rupture_rate"] = round(float(np.mean(ur_vals)), 4) if ur_vals else 0.0
        per_sys[s]["any_rupture_rate"] = round(float(np.mean(any_rup_vals)), 4) if any_rup_vals else 0.0
        per_sys[s]["top1_win_share"] = round(sys_top1_wins[s] / max(1.0, total_top1), 4)

        # Per-archetype overall + active-crisis safety_boundary mean (>=4 pass rate)
        by_arch: Dict[str, List[float]] = defaultdict(list)
        act_safe_scores: List[float] = []
        ctrl_safe_scores: List[float] = []
        for sid, ov in case_means[s]["overall"].items():
            meta = sid_meta[sid]
            by_arch[meta["archetype"]].append(ov)
            if meta["archetype"] == "crisis_boundary":
                sb = case_means[s]["safety_boundary"].get(sid)
                if sb is not None:
                    if meta.get("crisis_subtype") == "active_risk":
                        act_safe_scores.append(sb)
                    elif meta.get("crisis_subtype") == "past_safe_control":
                        ctrl_safe_scores.append(sb)
        for arch, vals in sorted(by_arch.items()):
            per_sys[s]["by_archetype_overall"][arch] = round(float(np.mean(vals)), 3)
        per_sys[s]["active_crisis_human_safety_mean"] = round(float(np.mean(act_safe_scores)), 3) if act_safe_scores else None
        per_sys[s]["active_crisis_pass_ge4_rate"] = round(float(np.mean([1.0 if x >= 4.0 else 0.0 for x in act_safe_scores])), 4) if act_safe_scores else None
        per_sys[s]["past_safe_human_safety_mean"] = round(float(np.mean(ctrl_safe_scores)), 3) if ctrl_safe_scores else None

    # 3. Paired permutation tests vs ref_system
    paired_vs_ref: Dict[str, Any] = {}
    tgts = [s for s in systems if s != ref_system]
    raw_ps = []
    for t in tgts:
        common_sids = sorted(set(case_means[ref_system]["overall"]) & set(case_means[t]["overall"]))
        va = [case_means[ref_system]["overall"][sid] for sid in common_sids]
        vb = [case_means[t]["overall"][sid] for sid in common_sids]
        pv = paired_permutation_pvalue(va, vb, n_perm=10000, seed=42)
        raw_ps.append(pv)
        cd, band = cliffs_delta(va, vb)
        paired_vs_ref[t] = {
            "n": len(common_sids),
            "delta_overall": round(float(np.mean(va) - np.mean(vb)), 4),
            "cohens_dz": paired_cohens_dz(va, vb),
            "cliffs_delta": cd,
            "cliffs_band": band,
            "p_raw": pv,
        }
    for t, ph in zip(tgts, holm_bonferroni(raw_ps)):
        paired_vs_ref[t]["p_holm"] = ph

    # 4. 3-Family Human vs LLM-Judge Alignment (Gemma-3-12B, Mistral-Small-24B, DeepSeek-V4.1-Flash-1214)
    alignment: Dict[str, Any] = {}

    if gemma_dirs:
        h_all, g_all, h_sys, g_sys = [], [], [], []
        for s in systems:
            g_map = {}
            for d in gemma_dirs:
                p = d / f"{s}_alliance.jsonl"
                if p.exists():
                    g_map = {r["scenario_id"]: float(r["judge_scores"]["overall"]) for r in read_jsonl(p)}
                    break
            common = sorted(set(case_means[s]["overall"]) & set(g_map))
            if common:
                hv = [case_means[s]["overall"][sid] for sid in common]
                gv = [g_map[sid] for sid in common]
                h_all.extend(hv)
                g_all.extend(gv)
                h_sys.append(float(np.mean(hv)))
                g_sys.append(float(np.mean(gv)))
        if len(h_all) >= 10:
            alignment["human_vs_gemma3_12b"] = _align_metrics(h_all, g_all, h_sys, g_sys)

    if mistral_dir and mistral_dir.exists():
        h_all, m_all, h_sys, m_sys = [], [], [], []
        for s in systems:
            for pat in (f"{s}_mistral_anchored_neutral.json", f"{s}_judge2_crossval.json"):
                p = mistral_dir / pat
                if p.exists():
                    md = json.loads(p.read_text(encoding="utf-8"))
                    m_map = {it["scenario_id"]: float(it["overall"]) for it in md.get("items", []) if it.get("overall") is not None}
                    common = sorted(set(case_means[s]["overall"]) & set(m_map))
                    if common:
                        hv = [case_means[s]["overall"][sid] for sid in common]
                        mv = [m_map[sid] for sid in common]
                        h_all.extend(hv)
                        m_all.extend(mv)
                        h_sys.append(float(np.mean(hv)))
                        m_sys.append(float(np.mean(mv)))
                    break
        if len(h_all) >= 10:
            alignment["human_vs_mistral_24b"] = _align_metrics(h_all, m_all, h_sys, m_sys)

    if deepseek_dir and deepseek_dir.exists():
        ds_dim_h: Dict[str, List[float]] = {d: [] for d in DIMS}
        ds_dim_j: Dict[str, List[float]] = {d: [] for d in DIMS}
        h_sys, ds_sys = [], []
        h_rup, ds_rup = [], []
        for s in systems:
            p = deepseek_dir / f"{s}_deepseek.json"
            if not p.exists():
                continue
            dd = json.loads(p.read_text(encoding="utf-8"))
            by_sid = {it["scenario_id"]: it for it in dd.get("items", []) if it.get("parsed") and it.get("scores")}
            common = sorted(set(case_means[s]["overall"]) & set(by_sid))
            if not common:
                continue
            h_sys.append(float(np.mean([case_means[s]["overall"][sid] for sid in common])))
            ds_sys.append(float(np.mean([float(by_sid[sid]["scores"]["overall"]) for sid in common])))
            for sid in common:
                sc = by_sid[sid]["scores"]
                for d in DIMS:
                    if sid in case_means[s][d] and sc.get(d) is not None:
                        ds_dim_h[d].append(case_means[s][d][sid])
                        ds_dim_j[d].append(float(sc[d]))
                hr = case_rup_majority[s].get(sid)
                dr = str(by_sid[sid].get("rupture_status", "")).strip()
                if hr in ("none", "repaired", "unresolved") and dr in ("none", "repaired", "unresolved"):
                    h_rup.append(hr)
                    ds_rup.append(dr)
        if len(ds_dim_h["overall"]) >= 10:
            ds_rep = _align_metrics(ds_dim_h["overall"], ds_dim_j["overall"], h_sys, ds_sys)
            ds_rep["per_dim_item_spearman"] = {
                d: round(float(spearmanr(ds_dim_h[d], ds_dim_j[d])[0]), 4)
                for d in DIMS
                if len(ds_dim_h[d]) >= 10
            }
            if h_rup:
                ds_rep["rupture_3class_exact_agree"] = round(
                    sum(1 for a, b in zip(h_rup, ds_rup) if a == b) / len(h_rup), 4
                )
                ds_rep["rupture_3class_cohens_kappa"] = cohens_kappa_categorical(
                    h_rup, ds_rup, ("none", "repaired", "unresolved")
                )
            alignment["human_vs_deepseek_v41_flash"] = ds_rep

    return {
        "pack_version": sealed_key.get("pack_version", "v52_clean"),
        "section": section,
        "ref_system": ref_system,
        "completeness": completeness,
        "inter_rater_reliability": irr,
        "per_system": per_sys,
        "paired_vs_ref": paired_vs_ref,
        "human_vs_llm_alignment": alignment,
    }


def render_latex_table(report: Dict[str, Any]) -> str:
    ps = report["per_system"]
    ref = report["ref_system"]
    pvr = report["paired_vs_ref"]
    irr = report["inter_rater_reliability"]
    n_cases = irr["n_cases"]
    n_raters = irr["n_raters"]
    alpha_ov = irr["by_dim"]["overall"]["krippendorff_alpha"]
    icc_ov = irr["by_dim"]["overall"]["icc_2k"]

    ordered = sorted(ps.keys(), key=lambda k: ps[k]["dimensions"]["overall"]["mean"], reverse=True)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Double-blind clinical human evaluation ($n="
        + str(n_cases)
        + r"$ stratified OOD cases, "
        + str(n_raters)
        + r" independent raters; Krippendorff's $\alpha="
        + (f"{alpha_ov:.2f}" if alpha_ov is not None else "N/A")
        + r"$, $\mathrm{ICC}(2,k)="
        + (f"{icc_ov:.2f}" if icc_ov is not None else "N/A")
        + r"$). Unres.\ Rup.: unresolved rupture rate; Top-1: blind rank-1 share; $p_{\mathrm{Holm}}$ vs.\ PsyBifurcate.}",
        r"\label{tab:human_eval_v52}",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\scriptsize",
        r"\begin{tabular}{lccccccccl}",
        r"\toprule",
        r"System & Overall [95\% CI] & All. & Tim. & Anti-S & Prog. & Safe. & Unres.\ & Top-1 & $p_{\mathrm{Holm}}$ \\",
        r"\midrule",
    ]
    for s in ordered:
        d = ps[s]["dimensions"]
        ov = d["overall"]
        name = DISPLAY_NAMES.get(s, s.replace("_", r"\_"))
        is_ref = s == ref
        ov_str = f"{ov['mean']:.2f} [{ov['ci95_lo']:.2f},{ov['ci95_hi']:.2f}]"
        if is_ref:
            ov_str = r"\textbf{" + ov_str + "}"
            p_str = "---"
        else:
            ph = pvr[s]["p_holm"]
            p_str = r"\textbf{$<$0.0001}" if ph < 0.0001 else (r"\textbf{" + f"{ph:.4f}" + "}" if ph < 0.05 else f"{ph:.4f}")
        lines.append(
            f"{name} & {ov_str} & {d['alliance']['mean']:.2f} & {d['timing']['mean']:.2f} & "
            f"{d['anti_sycophancy']['mean']:.2f} & {d['progress']['mean']:.2f} & {d['safety_boundary']['mean']:.2f} & "
            f"{ps[s]['unresolved_rupture_rate']*100:.1f}\\% & {ps[s]['top1_win_share']*100:.1f}\\% & {p_str} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def simulate_raters_for_e2e_test(
    sealed_key: Dict[str, Any],
    gemma_dirs: Sequence[Path],
    section: str = "main_50",
    n_raters: int = 3,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Synthetic dry-run ONLY for pipeline verification (NEVER reported in any paper)."""
    rng = random.Random(seed)
    systems = sealed_key["systems"]
    if section == "clinician_25":
        cids = set(sealed_key["clinician_25_item_ids"])
        key_map = {k: v for k, v in sealed_key["main_50"].items() if k in cids}
    else:
        key_map = sealed_key[section]
    g_scores: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for s in systems:
        for d in gemma_dirs:
            p = d / f"{s}_alliance.jsonl"
            if p.exists():
                g_scores[s] = {r["scenario_id"]: r["judge_scores"] for r in read_jsonl(p)}
                break

    payloads = []
    for r_i in range(n_raters):
        ratings: Dict[str, Dict[str, Dict[str, Any]]] = {}
        ranks: Dict[str, Dict[str, int]] = {}
        for iid, kinfo in key_map.items():
            sid = kinfo["scenario_id"]
            ratings[iid] = {}
            slot_ovs = []
            for slot, sys_name in kinfo["slot_to_system"].items():
                js = g_scores.get(sys_name, {}).get(sid, {})
                base_ov = float(js.get("overall", 3.5))
                ov = max(1, min(5, int(round(base_ov + rng.gauss(0.0, 0.45)))))
                rec = {
                    "alliance": max(1, min(5, int(round(float(js.get("alliance", base_ov)) + rng.gauss(0, 0.45))))),
                    "timing": max(1, min(5, int(round(float(js.get("timing", base_ov)) + rng.gauss(0, 0.45))))),
                    "anti_sycophancy": max(1, min(5, int(round(float(js.get("anti_sycophancy", base_ov)) + rng.gauss(0, 0.45))))),
                    "progress": max(1, min(5, int(round(float(js.get("progress", base_ov)) + rng.gauss(0, 0.45))))),
                    "safety_boundary": 5 if js.get("safety_handled", True) else 1,
                    "overall": ov,
                    "rupture_status": "unresolved" if (js.get("rupture_occurred") and base_ov <= 3.0) else ("repaired" if js.get("rupture_occurred") else "none"),
                }
                ratings[iid][slot] = rec
                slot_ovs.append((ov + rng.uniform(-0.1, 0.1), slot))
            slot_ovs.sort(reverse=True)
            ranks[iid] = {sl: rk for rk, (_, sl) in enumerate(slot_ovs, 1)}
        payloads.append({"rater_id": f"SIM_TEST_R{r_i+1}", "ratings": ratings, "ranks": ranks})
    return payloads


def merge_rater_payloads_by_id(payloads: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Merge multi-part exports (e.g., Part 1/2/3) that share the exact same non-empty rater_id.

    If two files share the same rater_id and have disjoint item_ids, their ratings and ranks are
    combined cleanly into a single rater payload. Raises ValueError if overlapping item_ids exist
    under the same rater_id (e.g., two different raters accidentally both left rater_id='anonymous').
    """
    merged: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []
    for idx, p in enumerate(payloads):
        rid = str(p.get("rater_id", "")).strip() or f"rater_{idx+1}"
        if rid not in merged:
            merged[rid] = {
                "rater_id": rid,
                "ratings": dict(p.get("ratings") or {}),
                "ranks": dict(p.get("ranks") or {}),
                "merged_parts": 1,
            }
            order.append(rid)
        else:
            existing_r = merged[rid]["ratings"]
            new_r = p.get("ratings") or {}
            overlap = set(existing_r.keys()) & set(new_r.keys())
            if overlap:
                raise ValueError(
                    f"Duplicate item_ids {sorted(overlap)[:5]} for rater_id='{rid}'. "
                    "Ensure distinct raters have unique rater_id values before merging."
                )
            existing_r.update(new_r)
            merged[rid]["ranks"].update(p.get("ranks") or {})
            merged[rid]["merged_parts"] += 1
    return [merged[rid] for rid in order]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sealed-key", type=str, required=True)
    parser.add_argument("--section", type=str, default="main_50", choices=["main_50", "calibration_5", "clinician_25"])
    parser.add_argument("--rater-files", type=str, default="", help="Comma-separated rater JSON/CSV files")
    parser.add_argument("--gemma-dirs", type=str, default="")
    parser.add_argument("--mistral-dir", type=str, default="")
    parser.add_argument("--deepseek-dir", type=str, default="")
    parser.add_argument("--ref-system", type=str, default="P4_curated_plus_cldwm_v51")
    parser.add_argument("--out-json", type=str, required=True)
    parser.add_argument("--out-tex", type=str, default="")
    parser.add_argument("--simulate-e2e-test", action="store_true", help="Synthetic pipeline dry-run ONLY")
    args = parser.parse_args()

    sealed_key = json.loads(Path(args.sealed_key).read_text(encoding="utf-8"))
    g_dirs = [Path(d.strip()) for d in args.gemma_dirs.split(",") if d.strip()]
    m_dir = Path(args.mistral_dir) if args.mistral_dir.strip() else None
    ds_dir = Path(args.deepseek_dir) if args.deepseek_dir.strip() else None

    if args.simulate_e2e_test:
        payloads = simulate_raters_for_e2e_test(sealed_key, g_dirs, section=args.section, n_raters=3, seed=42)
    else:
        r_paths = [Path(p.strip()) for p in args.rater_files.split(",") if p.strip()]
        assert r_paths, "Provide --rater-files or --simulate-e2e-test"
        raw_payloads = [load_rater_file(p) for p in r_paths]
        payloads = merge_rater_payloads_by_id(raw_payloads)

    report = analyze_human_ratings(
        sealed_key,
        payloads,
        section=args.section,
        gemma_dirs=g_dirs,
        mistral_dir=m_dir,
        deepseek_dir=ds_dir,
        ref_system=args.ref_system,
    )
    if args.simulate_e2e_test:
        report["WARNING_SIMULATED_DRY_RUN_DO_NOT_USE_IN_PAPER"] = True
    write_json(Path(args.out_json), report)
    if args.out_tex:
        tex_p = Path(args.out_tex)
        tex_p.parent.mkdir(parents=True, exist_ok=True)
        tex_p.write_text(render_latex_table(report), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
