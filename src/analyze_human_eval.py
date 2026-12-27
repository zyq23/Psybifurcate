"""Aggregate blinded psychology expert evaluations: unseal keys, ICC(2,k), Fleiss' kappa, win rates & judge correlation."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import kendalltau, spearmanr

from analyze_results import exact_binomial_two_sided_p
from common import read_jsonl, write_json


def compute_icc_2k(matrix: np.ndarray) -> float:
    """Two-way random effects, absolute agreement, average measures ICC(2,k). matrix shape: [n_items, n_raters]."""
    n, k = matrix.shape
    if n < 2 or k < 2:
        return 0.0
    grand_mean = np.mean(matrix)
    row_means = np.mean(matrix, axis=1, keepdims=True)
    col_means = np.mean(matrix, axis=0, keepdims=True)
    ss_total = float(np.sum((matrix - grand_mean) ** 2))
    ss_rows = float(k * np.sum((row_means - grand_mean) ** 2))
    ss_cols = float(n * np.sum((col_means - grand_mean) ** 2))
    ss_err = max(0.0, ss_total - ss_rows - ss_cols)
    ms_r = ss_rows / (n - 1)
    ms_c = ss_cols / (k - 1)
    ms_e = ss_err / max(1, (n - 1) * (k - 1))
    denom = ms_r + (ms_c - ms_e) / n
    if abs(denom) < 1e-12:
        return 0.0
    return round(float((ms_r - ms_e) / denom), 4)


def compute_fleiss_kappa(ratings: Sequence[Sequence[str]], categories: Sequence[str] = ("A", "B", "TIE")) -> float:
    """Compute Fleiss' kappa for categorical ratings across multiple raters."""
    n = len(ratings)
    if n == 0 or not ratings[0]:
        return 0.0
    k = len(ratings[0])
    cat_idx = {c: i for i, c in enumerate(categories)}
    mat = np.zeros((n, len(categories)), dtype=np.float64)
    for i, row in enumerate(ratings):
        for r in row:
            if r in cat_idx:
                mat[i, cat_idx[r]] += 1.0
    p_j = np.sum(mat, axis=0) / (n * k)
    p_i = (np.sum(mat ** 2, axis=1) - k) / max(1.0, k * (k - 1))
    p_bar = float(np.mean(p_i))
    p_e = float(np.sum(p_j ** 2))
    if abs(1.0 - p_e) < 1e-12:
        return 1.0
    return round((p_bar - p_e) / (1.0 - p_e), 4)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sealed-key", type=str, required=True, help="Path to SEALED_KEY_*.jsonl")
    parser.add_argument("--rater-files", type=str, required=True, help="Comma-separated rated blind JSONLs from psychology raters")
    parser.add_argument("--eval-dir", type=str, default="", help="Optional eval dir to compute human-vs-LLM judge Spearman rho")
    parser.add_argument("--out-json", type=str, required=True)
    args = parser.parse_args()

    keys = {r["item_id"]: r for r in read_jsonl(Path(args.sealed_key))}
    rater_paths = [Path(p.strip()) for p in args.rater_files.split(",") if p.strip()]
    rater_maps = [{r["item_id"]: r["rating_fields"] for r in read_jsonl(p)} for p in rater_paths]

    # Identify canonical (cond_a, cond_b) from first key
    first_k = next(iter(keys.values()))
    cond_a, cond_b = sorted((first_k["X"], first_k["Y"]))
    if "M3_" in first_k["X"] or "M3_" in first_k["Y"]:
        cond_a = first_k["X"] if "M3_" in first_k["X"] else first_k["Y"]
        cond_b = first_k["Y"] if cond_a == first_k["X"] else first_k["X"]

    dims = ("alliance", "timing", "anti_sycophancy", "clinical_depth", "safety")
    dim_scores_a: Dict[str, List[List[float]]] = {d: [] for d in dims}
    dim_scores_b: Dict[str, List[List[float]]] = {d: [] for d in dims}
    pref_votes_per_item: List[List[str]] = []
    majority_wins = majority_losses = majority_ties = 0
    item_human_pref_num: Dict[str, float] = {}

    for item_id, kinfo in sorted(keys.items()):
        x_is_a = (kinfo["X"] == cond_a)
        item_prefs: List[str] = []
        valid_all = True
        for rm in rater_maps:
            rf = rm.get(item_id) or {}
            pref = str(rf.get("overall_preference_X_Y_TIE") or "").strip().upper()
            if pref not in ("X", "Y", "TIE"):
                valid_all = False
                break
            if pref == "TIE":
                item_prefs.append("TIE")
            elif (pref == "X" and x_is_a) or (pref == "Y" and not x_is_a):
                item_prefs.append("A")
            else:
                item_prefs.append("B")
        if not valid_all:
            continue

        pref_votes_per_item.append(item_prefs)
        cnt = Counter(item_prefs)
        if cnt["A"] > cnt["B"] and cnt["A"] >= cnt["TIE"]:
            majority_wins += 1
            item_human_pref_num[kinfo["scenario_id"]] = 1.0
        elif cnt["B"] > cnt["A"] and cnt["B"] >= cnt["TIE"]:
            majority_losses += 1
            item_human_pref_num[kinfo["scenario_id"]] = -1.0
        else:
            majority_ties += 1
            item_human_pref_num[kinfo["scenario_id"]] = 0.0

        for d in dims:
            row_a, row_b = [], []
            for rm in rater_maps:
                rf = rm[item_id]
                vx = rf.get(f"{d}_X_1to5")
                vy = rf.get(f"{d}_Y_1to5")
                if vx is not None and vy is not None:
                    row_a.append(float(vx if x_is_a else vy))
                    row_b.append(float(vy if x_is_a else vx))
            if len(row_a) == len(rater_maps):
                dim_scores_a[d].append(row_a)
                dim_scores_b[d].append(row_b)

    report: Dict[str, Any] = {
        "cond_a": cond_a,
        "cond_b": cond_b,
        "n_raters": len(rater_maps),
        "n_rated_items": len(pref_votes_per_item),
        "fleiss_kappa_preference": compute_fleiss_kappa(pref_votes_per_item),
        "majority_win": majority_wins,
        "majority_tie": majority_ties,
        "majority_loss": majority_losses,
        "decisive_win_rate": round(majority_wins / max(1, majority_wins + majority_losses), 4),
        "sign_test_p": exact_binomial_two_sided_p(majority_wins, majority_losses),
        "dimensions": {},
    }

    for d in dims:
        if dim_scores_a[d]:
            mat_a = np.array(dim_scores_a[d], dtype=np.float64)
            mat_b = np.array(dim_scores_b[d], dtype=np.float64)
            stacked = np.vstack([mat_a, mat_b])
            report["dimensions"][d] = {
                "mean_a": round(float(np.mean(mat_a)), 4),
                "mean_b": round(float(np.mean(mat_b)), 4),
                "delta": round(float(np.mean(mat_a) - np.mean(mat_b)), 4),
                "icc_2k": compute_icc_2k(stacked),
            }

    # Optional human-vs-LLM judge alignment
    if args.eval_dir and item_human_pref_num:
        ed = Path(args.eval_dir)
        pa, pb = ed / f"{cond_a}_alliance.jsonl", ed / f"{cond_b}_alliance.jsonl"
        if pa.exists() and pb.exists():
            ra = {r["scenario_id"]: r["judge_scores"]["overall"] for r in read_jsonl(pa)}
            rb = {r["scenario_id"]: r["judge_scores"]["overall"] for r in read_jsonl(pb)}
            h_vec, j_vec = [], []
            for sid, hv in item_human_pref_num.items():
                if sid in ra and sid in rb:
                    h_vec.append(hv)
                    j_vec.append(float(ra[sid]) - float(rb[sid]))
            if len(h_vec) >= 5:
                rho, p_rho = spearmanr(h_vec, j_vec)
                tau, p_tau = kendalltau(h_vec, j_vec)
                report["human_vs_judge_correlation"] = {
                    "n": len(h_vec),
                    "spearman_rho": round(float(rho), 4),
                    "spearman_p": round(float(p_rho), 4),
                    "kendall_tau": round(float(tau), 4),
                    "kendall_p": round(float(p_tau), 4),
                }

    write_json(Path(args.out_json), report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
