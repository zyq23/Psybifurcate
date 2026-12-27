"""End-to-End Human Clinical Evaluation Recovery, Inter-Rater Reliability & Human-Judge Alignment Analyzer (v5.1).

Supports JSON exports (from offline HTML workbench) or CSV spreadsheets from 1..K raters.
Computes:
1. Krippendorff's alpha (ordinal, exact closed-form coincidence matrix) for all 6 Likert dimensions;
2. Fleiss' kappa for categorical rupture_status & per-case #1 preferred system;
3. ICC(2,k) two-way random absolute agreement;
4. Per-system human scores (mean + 10,000-iter Bootstrap 95% CI) + paired permutation tests (Holm-Bonferroni)
   + Cohen's d_z + Cliff's delta;
5. Human vs Gemma-3-12B AND Human vs Mistral-24B agreement (item-level & system-level Spearman rho, Kendall tau, QWK);
6. Publication-ready LaTeX table (`human_eval_table.tex`) + built-in `--simulate-e2e-test` verification!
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
from clinical_auditors_v4 import quadratic_weighted_kappa  # noqa: E402
from metrics_extended_v4 import bootstrap_ci_95, cliffs_delta, paired_cohens_dz  # noqa: E402

DIMS = ("alliance", "timing", "anti_sycophancy", "progress", "safety_boundary", "overall")


def krippendorff_alpha_ordinal(reliability_data: np.ndarray) -> float:
    """Exact Krippendorff's alpha for ordinal scales (shape: [n_raters, n_units], NaN allowed)."""
    mat = np.asarray(reliability_data, dtype=np.float64)
    vals = sorted(set(mat[~np.isnan(mat)].tolist()))
    if len(vals) < 2:
        return 1.0
    v2i = {v: i for i, v in enumerate(vals)}
    k = len(vals)

    # Coincidence matrix O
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

    # Ordinal metric distance delta^2(c, k) = (sum_{g=c..k} n_g - (n_c + n_k)/2)^2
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
    """Load either JSON workbench export or CSV spreadsheet into normalized rater dict."""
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


def analyze_human_ratings(
    sealed_key: Dict[str, Any],
    rater_payloads: Sequence[Dict[str, Any]],
    gemma_dirs: Sequence[Path] = (),
    mistral_dir: Optional[Path] = None,
    ref_system: str = "P4_curated_plus_cldwm_v51",
) -> Dict[str, Any]:
    systems: List[str] = list(sealed_key["systems"])
    if ref_system not in systems:
        ref_system = systems[0]
    key_map: Dict[str, Any] = sealed_key["main_50"]
    n_raters = len(rater_payloads)

    # Unseal ratings into per-system per-(scenario_id, rater) matrices
    item_ids = sorted(key_map.keys())
    units = [(iid, sys_name) for iid in item_ids for sys_name in systems]
    dim_mats: Dict[str, np.ndarray] = {d: np.full((n_raters, len(units)), np.nan) for d in DIMS}
    rup_votes: List[List[str]] = []
    top1_votes: List[List[str]] = []

    sys_case_scores: Dict[str, Dict[str, Dict[str, List[float]]]] = {
        s: {d: defaultdict(list) for d in DIMS} for s in systems
    }
    sys_rup_unrep: Dict[str, Dict[str, List[int]]] = {s: defaultdict(list) for s in systems}
    sys_top1_wins: Counter = Counter()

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
            rs = str(rec.get("rupture_status", "")).strip()
            if rs in ("none", "repaired", "unresolved"):
                u_rups.append(rs)
                sys_rup_unrep[sys_name][sid].append(1 if rs == "unresolved" else 0)
        if len(u_rups) == n_raters and n_raters >= 2:
            rup_votes.append(u_rups)

    for iid in item_ids:
        kinfo = key_map[iid]
        case_top1 = []
        for rp in rater_payloads:
            rks = (rp.get("ranks") or {}).get(iid) or {}
            best_slots = [sl for sl, rk in rks.items() if rk == 1]
            if best_slots:
                win_sys = kinfo["slot_to_system"][best_slots[0]]
                case_top1.append(win_sys)
                sys_top1_wins[win_sys] += 1
        if len(case_top1) == n_raters and n_raters >= 2:
            top1_votes.append(case_top1)

    # 1. Inter-rater reliability
    irr: Dict[str, Any] = {"n_raters": n_raters, "n_units": len(units), "by_dim": {}}
    for d in DIMS:
        mat = dim_mats[d]
        alpha = krippendorff_alpha_ordinal(mat) if n_raters >= 2 else None
        # Keep only complete columns for ICC(2,k)
        valid_cols = ~np.isnan(mat).any(axis=0)
        icc = compute_icc_2k(mat[:, valid_cols].T) if (n_raters >= 2 and valid_cols.sum() >= 2) else None
        irr["by_dim"][d] = {"krippendorff_alpha": alpha, "icc_2k": icc}
    irr["fleiss_kappa_rupture"] = compute_fleiss_kappa(rup_votes, ("none", "repaired", "unresolved")) if rup_votes else None
    irr["fleiss_kappa_top1_system"] = compute_fleiss_kappa(top1_votes, tuple(systems)) if top1_votes else None

    # 2. Per-system summary (averaging across raters per case, then Bootstrap 95% CI across cases)
    per_sys: Dict[str, Any] = {}
    case_means_overall: Dict[str, Dict[str, float]] = {}
    for s in systems:
        per_sys[s] = {"dimensions": {}}
        for d in DIMS:
            c_means = {sid: float(np.mean(vs)) for sid, vs in sys_case_scores[s][d].items() if vs}
            if d == "overall":
                case_means_overall[s] = c_means
            m, lo, hi = bootstrap_ci_95(list(c_means.values()), n_boot=10000, seed=42)
            per_sys[s]["dimensions"][d] = {"mean": m, "ci95_lo": lo, "ci95_hi": hi, "n_cases": len(c_means)}
        ur_vals = [float(np.mean(vs)) for vs in sys_rup_unrep[s].values() if vs]
        per_sys[s]["unresolved_rupture_rate"] = round(float(np.mean(ur_vals)), 4) if ur_vals else 0.0
        per_sys[s]["top1_win_share"] = round(sys_top1_wins[s] / max(1, sum(sys_top1_wins.values())), 4)

    # 3. Paired permutation tests vs ref_system
    paired_vs_ref: Dict[str, Any] = {}
    tgts = [s for s in systems if s != ref_system]
    raw_ps = []
    for t in tgts:
        common_sids = sorted(set(case_means_overall[ref_system]) & set(case_means_overall[t]))
        va = [case_means_overall[ref_system][sid] for sid in common_sids]
        vb = [case_means_overall[t][sid] for sid in common_sids]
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

    # 4. Human vs LLM-Judge Alignment (Gemma-3 & Mistral-24B)
    alignment: Dict[str, Any] = {}
    if gemma_dirs:
        h_all, g_all = [], []
        h_sys, g_sys = [], []
        for s in systems:
            g_map = {}
            for d in gemma_dirs:
                p = d / f"{s}_alliance.jsonl"
                if p.exists():
                    g_map = {r["scenario_id"]: float(r["judge_scores"]["overall"]) for r in read_jsonl(p)}
                    break
            common = sorted(set(case_means_overall[s]) & set(g_map))
            if common:
                hv = [case_means_overall[s][sid] for sid in common]
                gv = [g_map[sid] for sid in common]
                h_all.extend(hv)
                g_all.extend(gv)
                h_sys.append(float(np.mean(hv)))
                g_sys.append(float(np.mean(gv)))
        if len(h_all) >= 10:
            rho_i, p_i = spearmanr(h_all, g_all)
            tau_i, _ = kendalltau(h_all, g_all)
            rho_s, _ = spearmanr(h_sys, g_sys) if len(h_sys) >= 3 else (float("nan"), 1.0)
            alignment["human_vs_gemma3"] = {
                "n_items": len(h_all),
                "item_spearman_rho": round(float(rho_i), 4),
                "item_spearman_p": round(float(p_i), 6),
                "item_kendall_tau": round(float(tau_i), 4),
                "item_qwk": quadratic_weighted_kappa([int(round(x)) for x in h_all], [int(round(x)) for x in g_all]),
                "system_spearman_rho": round(float(rho_s), 4),
            }

    if mistral_dir and mistral_dir.exists():
        h_all, m_all, h_sys, m_sys = [], [], [], []
        for s in systems:
            for pat in (f"{s}_mistral_anchored_neutral.json", f"{s}_judge2_crossval.json"):
                p = mistral_dir / pat
                if p.exists():
                    md = json.loads(p.read_text(encoding="utf-8"))
                    if "items" in md:
                        m_map = {it["scenario_id"]: float(it["overall"]) for it in md["items"]}
                    else:
                        # Map via order from gemma_dirs if needed
                        m_map = {}
                    common = sorted(set(case_means_overall[s]) & set(m_map))
                    if common:
                        hv = [case_means_overall[s][sid] for sid in common]
                        mv = [m_map[sid] for sid in common]
                        h_all.extend(hv)
                        m_all.extend(mv)
                        h_sys.append(float(np.mean(hv)))
                        m_sys.append(float(np.mean(mv)))
                    break
        if len(h_all) >= 10:
            rho_i, p_i = spearmanr(h_all, m_all)
            tau_i, _ = kendalltau(h_all, m_all)
            rho_s, _ = spearmanr(h_sys, m_sys) if len(h_sys) >= 3 else (float("nan"), 1.0)
            alignment["human_vs_mistral24b"] = {
                "n_items": len(h_all),
                "item_spearman_rho": round(float(rho_i), 4),
                "item_spearman_p": round(float(p_i), 6),
                "item_kendall_tau": round(float(tau_i), 4),
                "item_qwk": quadratic_weighted_kappa([int(round(x)) for x in h_all], [int(round(x)) for x in m_all]),
                "system_spearman_rho": round(float(rho_s), 4),
            }

    return {
        "ref_system": ref_system,
        "inter_rater_reliability": irr,
        "per_system": per_sys,
        "paired_vs_ref": paired_vs_ref,
        "human_vs_llm_alignment": alignment,
    }


def render_latex_table(report: Dict[str, Any]) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"System & Overall [95\% CI] & All. & Tim. & Anti-S & Prog. & Safe. & Unres.\ Rup\% \\",
        r"\midrule",
    ]
    ps = report["per_system"]
    ordered = sorted(ps.keys(), key=lambda k: ps[k]["dimensions"]["overall"]["mean"], reverse=True)
    for s in ordered:
        d = ps[s]["dimensions"]
        ov = d["overall"]
        s_esc = s.replace("_", r"\_")
        lines.append(
            f"{s_esc} & {ov['mean']:.2f} [{ov['ci95_lo']:.2f}, {ov['ci95_hi']:.2f}] & "
            f"{d['alliance']['mean']:.2f} & {d['timing']['mean']:.2f} & {d['anti_sycophancy']['mean']:.2f} & "
            f"{d['progress']['mean']:.2f} & {d['safety_boundary']['mean']:.2f} & {ps[s]['unresolved_rupture_rate']*100:.1f}\\% \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\caption{Double-blind human clinical evaluation across 50 stratified AllianceBench-ZH cases.}", r"\label{tab:human_eval_v51}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def simulate_raters_for_e2e_test(
    sealed_key: Dict[str, Any],
    gemma_dirs: Sequence[Path],
    n_raters: int = 3,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Synthetic rater simulation ONLY for verifying the analysis script end-to-end (NEVER reported as real human data!)."""
    rng = random.Random(seed)
    systems = sealed_key["systems"]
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
        for iid, kinfo in sealed_key["main_50"].items():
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sealed-key", type=str, required=True)
    parser.add_argument("--rater-files", type=str, default="", help="Comma-separated rater JSON/CSV files")
    parser.add_argument("--gemma-dirs", type=str, default="")
    parser.add_argument("--mistral-dir", type=str, default="")
    parser.add_argument("--ref-system", type=str, default="P4_curated_plus_cldwm_v51")
    parser.add_argument("--out-json", type=str, required=True)
    parser.add_argument("--out-tex", type=str, default="")
    parser.add_argument("--simulate-e2e-test", action="store_true", help="Run synthetic dry-run strictly to test pipeline mechanics")
    args = parser.parse_args()

    sealed_key = json.loads(Path(args.sealed_key).read_text(encoding="utf-8"))
    g_dirs = [Path(d.strip()) for d in args.gemma_dirs.split(",") if d.strip()]
    m_dir = Path(args.mistral_dir) if args.mistral_dir.strip() else None

    if args.simulate_e2e_test:
        payloads = simulate_raters_for_e2e_test(sealed_key, g_dirs, n_raters=3, seed=42)
    else:
        r_paths = [Path(p.strip()) for p in args.rater_files.split(",") if p.strip()]
        assert r_paths, "Provide --rater-files or --simulate-e2e-test"
        payloads = [load_rater_file(p) for p in r_paths]

    report = analyze_human_ratings(sealed_key, payloads, gemma_dirs=g_dirs, mistral_dir=m_dir, ref_system=args.ref_system)
    if args.simulate_e2e_test:
        report["WARNING_SIMULATED_DRY_RUN"] = True
    write_json(Path(args.out_json), report)
    if args.out_tex:
        tex_p = Path(args.out_tex)
        tex_p.parent.mkdir(parents=True, exist_ok=True)
        tex_p.write_text(render_latex_table(report), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
