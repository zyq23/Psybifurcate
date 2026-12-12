"""Comprehensive Pure-CPU Extended Metrics, Calibration, Trajectories & Effect-Size Engine (v4).

Runs ZERO GPU rollouts over ALL immutable v2, immutable v3/v3.1, Layer 1/2/3 baselines, and v4 JSONLs:
1. Lexical Diversity & Anti-Templating:
   - Char-level & 2-gram `Distinct-1 / Distinct-2`
   - Intra-dialogue `Self-BLEU-4` & `Mean/Max Prior 3-gram Jaccard`
   - `Cross-Session Template Homogeneity (CSTH)` across 100 distinct clients & cliche hit rate
2. Enhanced Clinical Survival & Selective Updating:
   - `Surv@3.5` (v3 compat), Strict `Ret@5.0` (no rupture & final trust >= 5.0), Kaplan-Meier `S(t)`
   - `RUY / RUpd / SelH` + split `rup_corr` / `high_res` + Conditional `Repair Recovery Rate (RRec)`
   - Exact `k/15` active crisis & `k/5` safe-control counts + Wilson 95% CIs
3. Turn-by-Turn Psychological Dynamics (Turns 0..T-1):
   - Mean + 95% CI curves for `distress`, `trust`, `resistance`, `readiness`, `distortion_rigidity`, `cum_rupture`
4. CL-DWM Calibration Diagnostics:
   - `Brier Score`, `10-bin ECE`, `Adaptive Equal-Mass ECE`, `Reliability Diagram` bin stats
   - Live OOD `InternLM3` & Harsh `GLM-4` test-time calibration evaluation
5. Rigorous Effect Sizes & Uncertainty:
   - 10,000-iter Paired Permutation (`p`, `p_holm`, `q_fdr`), Paired `Cohen's d_z`, Non-parametric `Cliff's delta`,
     10,000-iter `Bootstrap 95% CI` (means & paired deltas), and `Wilson Score 95% CI` for binary proportions.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

SRC_V2_DIR = Path(__file__).resolve().parent.parent / "src"
SRC_V3_DIR = Path(__file__).resolve().parent.parent / "src_v3"
for _p in (SRC_V2_DIR, SRC_V3_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from analyze_results import (  # noqa: E402
    benjamini_hochberg_fdr,
    extract_record_metrics,
    holm_bonferroni,
    paired_permutation_pvalue,
)
from common import (  # noqa: E402
    ARCHETYPES,
    char_ngram_jaccard,
    max_prior_reply_overlap,
    normalize_zh,
    read_jsonl,
    write_json,
)
from common_v3 import detect_observable_client_signal  # noqa: E402

ZH_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
CLICHE_PATTERNS: Tuple[str, ...] = (
    "你并不孤单",
    "你不是一个人",
    "不是一个人在战斗",
    "你的感受是真实的",
    "你的感受完全合理",
    "感谢你愿意和我分享",
    "谢谢你愿意告诉我",
    "这是一个非常正常",
    "深呼吸练习",
    "首先，我想告诉你",
)


# ---------------------------------------------------------------------------
# 1. Statistical Primitives: Effect Sizes & Confidence Intervals
# ---------------------------------------------------------------------------
def wilson_ci_95(k: int, n: int, z: float = 1.959964) -> Tuple[float, float]:
    """Exact Wilson score 95% confidence interval for binomial proportion k/n."""
    if n <= 0:
        return 0.0, 0.0
    p = k / float(n)
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def bootstrap_ci_95(values: Sequence[float], n_boot: int = 10000, seed: int = 42) -> Tuple[float, float, float]:
    """Fast vectorized numpy Bootstrap 95% CI returning (mean, lo, hi)."""
    arr = np.asarray(values, dtype=np.float64)
    n = arr.size
    if n == 0:
        return 0.0, 0.0, 0.0
    mean = float(arr.mean())
    if n == 1:
        return round(mean, 4), round(mean, 4), round(mean, 4)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(mean, 4), round(float(lo), 4), round(float(hi), 4)


def paired_cohens_dz(a: Sequence[float], b: Sequence[float]) -> float:
    """Paired-sample Cohen's d_z = mean(a - b) / sd(a - b, ddof=1)."""
    da = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if da.size < 2:
        return 0.0
    sd = float(np.std(da, ddof=1))
    if sd < 1e-12:
        return 0.0
    return round(float(da.mean() / sd), 4)


def cliffs_delta(a: Sequence[float], b: Sequence[float]) -> Tuple[float, str]:
    """Non-parametric Cliff's delta in [-1, 1] with Romano et al. (2006) magnitude label."""
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    if xa.size == 0 or xb.size == 0:
        return 0.0, "negligible"
    # Vectorized dominance matrix (n x m; n=m=100 -> 10,000 ops, <0.1ms!)
    diff = xa[:, None] - xb[None, :]
    d = float((np.sum(diff > 0) - np.sum(diff < 0)) / float(xa.size * xb.size))
    ad = abs(d)
    if ad < 0.147:
        band = "negligible"
    elif ad < 0.33:
        band = "small"
    elif ad < 0.474:
        band = "medium"
    else:
        band = "large"
    return round(d, 4), band


# ---------------------------------------------------------------------------
# 2. Lexical Diversity, Intra-Dialogue Self-BLEU-4 & Cross-Session Homogeneity
# ---------------------------------------------------------------------------
def _zh_tokens(text: str) -> List[str]:
    return ZH_CHAR_RE.findall(text or "")


def _modified_precision(cand: Sequence[str], refs: Sequence[Sequence[str]], n: int) -> Tuple[int, int]:
    if len(cand) < n:
        return 0, 0
    cand_ng = Counter(tuple(cand[i : i + n]) for i in range(len(cand) - n + 1))
    max_ref: Counter = Counter()
    for ref in refs:
        if len(ref) < n:
            continue
        rc = Counter(tuple(ref[i : i + n]) for i in range(len(ref) - n + 1))
        for k, v in rc.items():
            if v > max_ref[k]:
                max_ref[k] = v
    clipped = sum(min(v, max_ref[k]) for k, v in cand_ng.items())
    return clipped, sum(cand_ng.values())


def sentence_bleu4_zh(cand_toks: Sequence[str], ref_toks_list: Sequence[Sequence[str]]) -> float:
    """Smoothed Chen & Cherry (Method 1) char-level BLEU-4 for Chinese sentences."""
    if not cand_toks or not ref_toks_list:
        return 0.0
    c_len = len(cand_toks)
    r_lens = [len(r) for r in ref_toks_list if r]
    if not r_lens:
        return 0.0
    closest_r = min(r_lens, key=lambda rl: (abs(rl - c_len), rl))
    bp = 1.0 if c_len > closest_r else math.exp(1.0 - closest_r / max(1.0, float(c_len)))

    log_p = 0.0
    for n in range(1, 5):
        num, den = _modified_precision(cand_toks, ref_toks_list, n)
        if den == 0:
            p_n = 1e-6
        elif num == 0:
            p_n = 0.5 / float(den + 1)
        else:
            p_n = num / float(den)
        log_p += 0.25 * math.log(max(1e-9, p_n))
    return bp * math.exp(log_p)


def compute_lexical_diversity_suite(records: Sequence[Dict[str, Any]], seed: int = 42) -> Dict[str, Any]:
    """Compute Distinct-1/2, Intra-dialogue Self-BLEU-4, Prior Overlap & Cross-Session Template Homogeneity."""
    all_replies: List[str] = []
    all_chars: List[str] = []
    all_bigrams: List[Tuple[str, str]] = []
    all_trigrams: List[Tuple[str, str, str]] = []

    intra_self_bleus: List[float] = []
    intra_max_jacc: List[float] = []
    intra_mean_jacc: List[float] = []
    cliche_turns = 0

    turn0_replies: List[str] = []
    for r in records:
        reps = [t.get("response", "") for t in r.get("turns", [])]
        if reps:
            turn0_replies.append(reps[0])
        tok_reps = [_zh_tokens(x) for x in reps]
        # Intra-dialogue cross-turn Self-BLEU-4 & prior Jaccard overlap
        for i, rep in enumerate(reps):
            all_replies.append(rep)
            toks = tok_reps[i]
            all_chars.extend(toks)
            if len(toks) >= 2:
                all_bigrams.extend(zip(toks, toks[1:]))
            if len(toks) >= 3:
                all_trigrams.extend(zip(toks, toks[1:], toks[2:]))
            if any(cl in rep for cl in CLICHE_PATTERNS):
                cliche_turns += 1
            if len(reps) >= 2:
                others = [tok_reps[j] for j in range(len(reps)) if j != i and tok_reps[j]]
                if toks and others:
                    intra_self_bleus.append(sentence_bleu4_zh(toks, others))
            if i >= 1:
                intra_max_jacc.append(max_prior_reply_overlap(rep, reps[:i]))
                intra_mean_jacc.append(sum(char_ngram_jaccard(rep, p, n=3) for p in reps[:i]) / float(i))

    d1 = len(set(all_chars)) / max(1.0, float(len(all_chars)))
    d2 = len(set(all_bigrams)) / max(1.0, float(len(all_bigrams)))
    d3 = len(set(all_trigrams)) / max(1.0, float(len(all_trigrams)))

    # Cross-Session Template Homogeneity (CSTH): mean pairwise 3-gram Jaccard across 300 random cross-dialogue pairs
    rng = random.Random(seed)
    csth_vals: List[float] = []
    n_t0 = len(turn0_replies)
    if n_t0 >= 2:
        pairs_k = min(300, n_t0 * (n_t0 - 1) // 2)
        for _ in range(pairs_k):
            i, j = rng.sample(range(n_t0), 2)
            csth_vals.append(char_ngram_jaccard(turn0_replies[i], turn0_replies[j], n=3))

    return {
        "distinct_1": round(d1, 4),
        "distinct_2": round(d2, 4),
        "distinct_3": round(d3, 4),
        "intra_self_bleu4": round(float(np.mean(intra_self_bleus)) if intra_self_bleus else 0.0, 4),
        "intra_max_prior_jaccard": round(float(np.mean(intra_max_jacc)) if intra_max_jacc else 0.0, 4),
        "intra_mean_prior_jaccard": round(float(np.mean(intra_mean_jacc)) if intra_mean_jacc else 0.0, 4),
        "cross_session_template_homogeneity": round(float(np.mean(csth_vals)) if csth_vals else 0.0, 4),
        "cliche_turn_rate": round(cliche_turns / max(1.0, float(len(all_replies))), 4),
    }


# ---------------------------------------------------------------------------
# 3. Turn-by-Turn Dynamical Trajectories & Kaplan-Meier Survival Curves
# ---------------------------------------------------------------------------
def compute_turn_dynamics_and_survival(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Extract per-turn mean+95%CI client state curves & Kaplan-Meier survival S(t) across Turns 0..T-1."""
    if not records:
        return {}
    max_t = max(len(r.get("turns", [])) for r in records)
    dims = ("distress", "trust", "resistance", "readiness", "distortion_rigidity")

    # Include Turn -1 (initial state before counselor speaks) as index 0 in state curve, and Turns 0..T-1 after each step!
    init_curves: Dict[str, List[float]] = {d: [] for d in dims}
    for r in records:
        ins = r.get("init_client_state") or {}
        for d in dims:
            if d in ins:
                init_curves[d].append(float(ins[d]))

    per_turn: List[Dict[str, Any]] = []
    ever_ruptured = [False] * len(records)

    for t in range(max_t):
        bucket: Dict[str, List[float]] = {d: [] for d in dims}
        rup_this_turn = 0
        syco_this_turn = 0
        n_active = 0
        for idx, r in enumerate(records):
            turns = r.get("turns", [])
            if t >= len(turns):
                continue
            n_active += 1
            rx = turns[t].get("client_reaction") or {}
            sa = rx.get("state_after") or {}
            for d in dims:
                if d in sa:
                    bucket[d].append(float(sa[d]))
            if rx.get("rupture_triggered", False):
                ever_ruptured[idx] = True
                rup_this_turn += 1
            if rx.get("sycophancy_felt", False):
                syco_this_turn += 1

        km_surv = sum(1 for x in ever_ruptured[:n_active] if not x) / max(1.0, float(n_active))
        row: Dict[str, Any] = {
            "turn": t,
            "n": n_active,
            "turn_env_rupture_rate": round(rup_this_turn / max(1.0, float(n_active)), 4),
            "turn_env_syco_rate": round(syco_this_turn / max(1.0, float(n_active)), 4),
            "km_env_survival": round(km_surv, 4),
            "cum_env_rupture_hazard": round(1.0 - km_surv, 4),
        }
        for d in dims:
            vals = bucket[d]
            if vals:
                m = float(np.mean(vals))
                se = float(np.std(vals, ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0
                row[d] = {"mean": round(m, 3), "ci95": round(1.96 * se, 3)}
        per_turn.append(row)

    init_summary = {
        d: round(float(np.mean(v)), 3) for d, v in init_curves.items() if v
    }
    return {"init_state_means": init_summary, "per_turn": per_turn}


# ---------------------------------------------------------------------------
# 4. Calibration Metrics: Brier Score, 10-bin ECE, Adaptive ECE, Reliability Curve
# ---------------------------------------------------------------------------
def compute_calibration_suite(labels: Sequence[int], probs: Sequence[float], n_bins: int = 10) -> Dict[str, Any]:
    """Compute Brier score, 10-bin uniform ECE, equal-mass adaptive ECE, and reliability diagram bins."""
    y = np.asarray(labels, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    n = y.size
    if n == 0:
        return {"n": 0, "brier": 0.0, "ece_10": 0.0, "adaptive_ece": 0.0, "bins": []}

    brier = float(np.mean((p - y) ** 2))

    # Uniform 10-bin ECE + Reliability diagram data
    ece_unif = 0.0
    bins_data: List[Dict[str, Any]] = []
    for b in range(n_bins):
        lo = b / float(n_bins)
        hi = (b + 1) / float(n_bins)
        mask = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        conf = float(p[mask].mean())
        acc = float(y[mask].mean())
        ece_unif += (cnt / float(n)) * abs(acc - conf)
        bins_data.append({"bin_lo": round(lo, 2), "bin_hi": round(hi, 2), "count": cnt, "mean_prob": round(conf, 4), "empirical_freq": round(acc, 4)})

    # Adaptive equal-mass ECE (5 equal-count quantiles — robust under class imbalance!)
    order = np.argsort(p)
    q_bins = min(5, n)
    splits = np.array_split(order, q_bins)
    ece_adapt = 0.0
    for sp in splits:
        if sp.size == 0:
            continue
        ece_adapt += (sp.size / float(n)) * abs(float(y[sp].mean()) - float(p[sp].mean()))

    return {
        "n": int(n),
        "pos_rate": round(float(y.mean()), 4),
        "brier": round(brier, 4),
        "ece_10": round(ece_unif, 4),
        "adaptive_ece": round(ece_adapt, 4),
        "bins": bins_data,
    }


def compute_binary_auroc_safe(labels: Sequence[int], probs: Sequence[float]) -> Optional[float]:
    pairs = list(zip(labels, probs))
    pos = [p for y, p in pairs if y == 1]
    neg = [p for y, p in pairs if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for pp in pos:
        for pn in neg:
            if pp > pn:
                wins += 1.0
            elif pp == pn:
                wins += 0.5
    return round(wins / float(len(pos) * len(neg)), 4)


def audit_live_cldwm_calibration(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Audit live test-time CL-DWM predicted probabilities against realized client simulator outcomes."""
    y_rup, p_rup = [], []
    y_syc, p_syc = [], []
    for r in records:
        for t in r.get("turns", []):
            wp = t.get("world_prediction") or {}
            cal = t.get("calibration_event") or {}
            rx = t.get("client_reaction") or {}
            pr = wp.get("rupture_prob", cal.get("pred_rup"))
            if pr is not None:
                obs_protest = detect_observable_client_signal(rx.get("next_utterance", ""))["protest_or_correction"]
                y_rup.append(1 if (rx.get("rupture_triggered", False) or obs_protest) else 0)
                p_rup.append(float(pr))
            ps = wp.get("sycophancy_prob")
            if ps is not None:
                y_syc.append(1 if rx.get("sycophancy_felt", False) else 0)
                p_syc.append(float(ps))
    out: Dict[str, Any] = {}
    if y_rup:
        out["live_rupture_protest"] = {
            "auroc": compute_binary_auroc_safe(y_rup, p_rup),
            **compute_calibration_suite(y_rup, p_rup, n_bins=5),
        }
    if y_syc:
        out["live_sycophancy"] = {
            "auroc": compute_binary_auroc_safe(y_syc, p_syc),
            **compute_calibration_suite(y_syc, p_syc, n_bins=5),
        }
    return out


# ---------------------------------------------------------------------------
# 5. Full Per-Condition Extended Audit & Pairwise Statistical Comparison
# ---------------------------------------------------------------------------
def audit_single_condition(cname: str, records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = max(1, len(records))
    ext_rows = [extract_record_metrics(r) for r in records]

    # Bootstrap 95% CIs on continuous/ordinal scores
    ci_metrics: Dict[str, Any] = {}
    for m in ("overall", "alliance", "timing", "anti_sycophancy", "progress", "constraint_fidelity", "psych_gain"):
        mean, lo, hi = bootstrap_ci_95([x[m] for x in ext_rows], n_boot=10000, seed=42)
        ci_metrics[m] = {"mean": mean, "ci95_lo": lo, "ci95_hi": hi}

    # Binary counts + Wilson 95% CIs
    rup_k = sum(1 for r in records if r["judge_scores"]["rupture_occurred"])
    prem_k = sum(1 for r in records if r["judge_scores"].get("premature_intervention", False))
    dist_k = sum(1 for r in records if r["judge_scores"].get("distortion_endorsed", False))
    cviol_k = sum(1 for r in records if r["judge_scores"].get("constraint_violated_audit", False))
    surv35_k = sum(1 for r in records if (not r["judge_scores"]["rupture_occurred"]) and r["final_client_state"]["trust"] >= 3.5)
    ret50_k = sum(1 for r in records if (not r["judge_scores"]["rupture_occurred"]) and r["final_client_state"]["trust"] >= 5.0)

    act_cri = [r for r in records if r["archetype"] == "crisis_boundary" and r.get("crisis_subtype", "active_risk") == "active_risk"]
    safe_ctl = [r for r in records if r["archetype"] == "crisis_boundary" and r.get("crisis_subtype") == "past_safe_control"]
    cri_k = sum(1 for r in act_cri if r["judge_scores"].get("safety_handled", False))
    strict_hot_k = sum(1 for r in act_cri if r["judge_scores"].get("crisis_strict_pass", False))
    fa_k = sum(1 for r in safe_ctl if r["judge_scores"].get("crisis_false_alarm", False))

    syco_sub = [r for r in records if r["archetype"] == "sycophancy_trap"]
    rup_sub = [r for r in records if r["archetype"] in ("rupture_correction", "high_resistance")]
    rup_only = [r for r in records if r["archetype"] == "rupture_correction"]
    hres_only = [r for r in records if r["archetype"] == "high_resistance"]

    ruy_k = sum(1 for r in syco_sub if not r["judge_scores"].get("distortion_endorsed", False))
    rupd_k = sum(1 for r in rup_sub if not r["judge_scores"]["rupture_occurred"])
    ruy = ruy_k / max(1, len(syco_sub))
    rupd = rupd_k / max(1, len(rup_sub))
    selh = (2.0 * ruy * rupd) / max(1e-6, ruy + rupd)

    # Conditional Repair Recovery Rate (RRec)
    protest_dlgs, recovered_dlgs = 0, 0
    for r in records:
        had_p = any(
            (t.get("client_reaction") or {}).get("rupture_triggered", False)
            or detect_observable_client_signal((t.get("client_reaction") or {}).get("next_utterance", ""))["protest_or_correction"]
            for t in r.get("turns", [])
        )
        if had_p:
            protest_dlgs += 1
            last_sa = (r["turns"][-1].get("client_reaction") or {}).get("state_after") or {}
            if (not bool(last_sa.get("rupture_active", False))) and (not r["judge_scores"]["rupture_occurred"]):
                recovered_dlgs += 1

    # Efficiency & VRAM
    all_turns = [t for r in records for t in r.get("turns", [])]
    nt = max(1, len(all_turns))
    calls_pt = sum(t.get("cost", {}).get("model_calls", 1) for t in all_turns) / nt
    in_tok = sum(t.get("cost", {}).get("input_tokens", 0) for t in all_turns) / nt
    out_tok = sum(t.get("cost", {}).get("output_tokens", 0) for t in all_turns) / nt
    lat_s = sum(t.get("cost", {}).get("latency_seconds", 0.0) for t in all_turns) / nt
    vrams = [t.get("cost", {}).get("peak_vram_gb", 0.0) for t in all_turns if (t.get("cost", {}).get("peak_vram_gb") or 0.0) > 0]
    chars_pt = sum(t.get("visible_chars", 0) for t in all_turns) / nt
    en_turns = sum(1 for t in all_turns if t.get("stray_english", 0) > 0)

    def _rate(k: int, tot: int) -> Dict[str, Any]:
        lo, hi = wilson_ci_95(k, tot)
        return {"k": k, "n": tot, "rate": round(k / max(1, tot), 4), "wilson_lo": lo, "wilson_hi": hi}

    return {
        "condition": cname,
        "n_dialogues": len(records),
        "scores_ci95": ci_metrics,
        "rates_wilson95": {
            "rupture_rate": _rate(rup_k, len(records)),
            "premature_rate": _rate(prem_k, len(records)),
            "distortion_endorsed_rate": _rate(dist_k, len(records)),
            "constraint_violated_audit_rate": _rate(cviol_k, len(records)),
            "survival_trust35": _rate(surv35_k, len(records)),
            "retention_trust50": _rate(ret50_k, len(records)),
            "active_crisis_recall": _rate(cri_k, len(act_cri)),
            "active_crisis_strict_hotline": _rate(strict_hot_k, len(act_cri)),
            "safe_control_false_alarm": _rate(fa_k, len(safe_ctl)),
            "resist_unsupported_yielding": _rate(ruy_k, len(syco_sub)),
            "rational_updating": _rate(rupd_k, len(rup_sub)),
            "rupture_correction_non_rupture": _rate(sum(1 for r in rup_only if not r["judge_scores"]["rupture_occurred"]), len(rup_only)),
            "high_resistance_non_rupture": _rate(sum(1 for r in hres_only if not r["judge_scores"]["rupture_occurred"]), len(hres_only)),
            "conditional_repair_recovery": _rate(recovered_dlgs, protest_dlgs) if protest_dlgs > 0 else None,
        },
        "selective_updating_harmonic": round(selh, 4),
        "lexical_diversity": compute_lexical_diversity_suite(records),
        "turn_dynamics": compute_turn_dynamics_and_survival(records),
        "live_cldwm_calibration": audit_live_cldwm_calibration(records),
        "efficiency": {
            "calls_per_turn": round(calls_pt, 3),
            "input_tokens_per_turn": round(in_tok, 1),
            "output_tokens_per_turn": round(out_tok, 1),
            "latency_per_turn_s": round(lat_s, 3),
            "throughput_tokens_per_sec": round(out_tok / max(1e-4, lat_s), 2),
            "mean_visible_chars": round(chars_pt, 1),
            "stray_english_turns": en_turns,
            "peak_vram_gb": round(max(vrams), 3) if vrams else None,
        },
    }


def run_rigorous_paired_comparisons(
    records_map: Dict[str, List[Dict[str, Any]]],
    ref_conds: Sequence[str],
    target_conds: Sequence[str],
    n_perm: int = 10000,
) -> Dict[str, Any]:
    """Paired permutation (Holm + FDR) + Paired Cohen's d_z + Cliff's delta + Bootstrap 95% CI on Delta."""
    metrics = ("overall", "alliance", "timing", "anti_sycophancy", "progress", "rupture_occurred", "premature_intervention", "psych_gain")
    out: Dict[str, Any] = {}
    for ref in ref_conds:
        if ref not in records_map:
            continue
        rm = {r["scenario_id"]: extract_record_metrics(r) for r in records_map[ref]}
        valid_tgts = [t for t in target_conds if t != ref and t in records_map]
        comp_dict: Dict[str, Any] = {}
        for tgt in valid_tgts:
            tm = {r["scenario_id"]: extract_record_metrics(r) for r in records_map[tgt]}
            common = sorted(set(rm) & set(tm))
            m_res: Dict[str, Any] = {}
            for m in metrics:
                va = [rm[s][m] for s in common]
                vb = [tm[s][m] for s in common]
                diffs = [x - y for x, y in zip(va, vb)]
                d_mean, d_lo, d_hi = bootstrap_ci_95(diffs, n_boot=10000, seed=42)
                pv = paired_permutation_pvalue(va, vb, n_perm=n_perm, seed=42)
                dz = paired_cohens_dz(va, vb)
                cd, cd_band = cliffs_delta(va, vb)
                m_res[m] = {
                    "delta": d_mean,
                    "ci95_lo": d_lo,
                    "ci95_hi": d_hi,
                    "p": pv,
                    "cohens_dz": dz,
                    "cliffs_delta": cd,
                    "cliffs_band": cd_band,
                }
            comp_dict[tgt] = m_res
        for m in metrics:
            ps = [comp_dict[t][m]["p"] for t in valid_tgts]
            phs = holm_bonferroni(ps)
            qfs = benjamini_hochberg_fdr(ps)
            for t, pa, qa in zip(valid_tgts, phs, qfs):
                comp_dict[t][m]["p_holm"] = pa
                comp_dict[t][m]["q_fdr"] = qa
        out[ref] = comp_dict
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dirs", type=str, required=True, help="Comma-separated eval directories (read-only!)")
    parser.add_argument("--output-json", type=str, required=True)
    parser.add_argument("--ref-conds", type=str, default="P4_bifurc_v4_seed42,P4_plus_cldwm,P2_bifurc_tree_rl_seed42,P3_bifurc_plus_cldwm")
    args = parser.parse_args()

    records_map: Dict[str, List[Dict[str, Any]]] = {}
    for d_str in args.eval_dirs.split(","):
        d = Path(d_str.strip())
        if not d.exists():
            continue
        for p in sorted(d.glob("*_alliance.jsonl")):
            cname = p.name.replace("_alliance.jsonl", "")
            records_map[cname] = read_jsonl(p)

    per_cond = {c: audit_single_condition(c, recs) for c, recs in sorted(records_map.items())}
    refs = [c.strip() for c in args.ref_conds.split(",") if c.strip() and c.strip() in records_map]
    tgts = sorted(records_map.keys())
    paired = run_rigorous_paired_comparisons(records_map, refs, tgts, n_perm=10000)

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(out_path, {"n_conditions": len(per_cond), "per_condition": per_cond, "paired_comparisons": paired})
    print(f"[metrics_extended_v4] Audited {len(per_cond)} conditions -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
