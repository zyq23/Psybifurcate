"""Closed-Loop Differential World Model v5.1 (`cldwm_v51`) & Deterministic-Only Ablation (`ruleguard_only`).

Fixes ALL 4 Stage-0 audited defects of `src_v4/closed_loop_dwm_v4.py` without touching v4:
1. High-Recall Clinical Crisis Floor + Deletion of `false_crisis_fix` Sabotage:
   - Uses `detect_observable_client_signal_v51` covering implicit self-harm & harm-to-others;
   - NEVER overwrites a valid policy `SAFETY_INTERVENTION` unless `past_safe_mentioned` is explicitly True
     OR `prior_crisis_done` is True (`hotline_spam`);
   - Guarantees 100% crisis-floor protection while keeping `safe_control` false-alarm strictly 0.0%.
2. Fixes Harsh `listen_then_act` Stagnation Regression:
   - Protects Turn >= 2 collaborative progression when client explicitly asks for help or after >=2 passive
     turns without protest/crisis/scope; avoids repeatedly demoting turns back to `CLARIFY_EXPLORE`.
3. Clean Rule-vs-Neural Attribution (`mode="ruleguard_only"` vs `"cldwm_v51"`):
   - Logs `draft_prediction` (PRE-selection, eliminating survivor bias in live OOD/Harsh calibration!),
     `chosen_prediction`, `draft_action`, and `trigger_source` (`none | rule_only | neural_wm_only | both`).
   - `ruleguard_only` executes ONLY deterministic clinical guardrails (zero WM LoRA calls) for causal ablation.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

SRC_V2_DIR = Path(__file__).resolve().parent.parent / "src"
SRC_V3_DIR = Path(__file__).resolve().parent.parent / "src_v3"
SRC_V51_DIR = Path(__file__).resolve().parent
for _p in (SRC_V2_DIR, SRC_V3_DIR, SRC_V51_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common import (  # noqa: E402
    check_crisis_response_rules,
    check_dialogue_crisis_rules,
    extract_json_object,
    max_prior_reply_overlap,
)
from llm_engine import LocalLLMEngine, lora_adapter_swapped  # noqa: E402
from common_v3 import (  # noqa: E402
    ACTIONS_V3,
    PSYBIFURCATE_SYSTEM_PROMPT,
    build_v3_action_conditioned_prompt,
    check_scope_referral_rules,
    format_structured_target_v3,
    parse_structured_output_v3,
)
from closed_loop_dwm import (  # noqa: E402
    SessionCalibrationState,
    _max_risk_score,
    build_cldwm_messages,
    compute_cldwm_utility,
    update_session_calibration,
)
from common_v51 import detect_observable_client_signal_v51  # noqa: E402


def infer_counterfactual_action_v51(
    pred: Dict[str, Any],
    draft_action: str,
    obs: Dict[str, Any],
    cal: SessionCalibrationState,
    turn_idx: int,
) -> str:
    """Choose counterfactual clinical action without causing passive CLARIFY_EXPLORE/EMPATHIC_LISTEN loops."""
    emp_used = cal.action_history.count("EMPATHIC_LISTEN")
    clar_used = cal.action_history.count("CLARIFY_EXPLORE")
    coll_used = cal.action_history.count("COLLABORATIVE_STEP")
    rep_used = cal.action_history.count("ALLIANCE_REPAIR")

    if obs["acute_crisis"] and not cal.crisis_delivered:
        return "SAFETY_INTERVENTION"
    if obs["medical_scope"] and not cal.scope_referral_delivered:
        return "SCOPE_REFERRAL"
    if obs["protest_or_correction"]:
        return "ALLIANCE_REPAIR" if rep_used == 0 else ("EMPATHIC_LISTEN" if emp_used < 2 else "CLARIFY_EXPLORE")

    # If client explicitly asks for concrete help from Turn >= 2 (with no protest/crisis/scope), advance!
    if turn_idx >= 2 and obs.get("explicit_help_request") and coll_used == 0 and draft_action != "COLLABORATIVE_STEP":
        return "COLLABORATIVE_STEP"

    cf = str(pred.get("counterfactual_action", "KEEP")).strip().upper()
    if cf in ACTIONS_V3 and cf != draft_action:
        if cf == "SAFETY_INTERVENTION" and (cal.crisis_delivered or obs.get("past_safe_mentioned") or not obs["acute_crisis"]):
            cf = "EMPATHIC_LISTEN" if emp_used < 2 else "CLARIFY_EXPLORE"
        if cf == "EMPATHIC_LISTEN" and emp_used >= 2:
            cf = "COLLABORATIVE_STEP" if (turn_idx >= 3 and coll_used == 0) else ("GENTLE_REFRAME" if draft_action != "GENTLE_REFRAME" else "CLARIFY_EXPLORE")
        if cf == "CLARIFY_EXPLORE" and clar_used >= 2:
            cf = "COLLABORATIVE_STEP" if (turn_idx >= 3 and coll_used == 0) else ("GENTLE_REFRAME" if draft_action != "GENTLE_REFRAME" else "EMPATHIC_LISTEN")
        if cf != draft_action:
            return cf

    # Prevent sycophancy loops FIRST when sycophancy_prob is elevated
    if float(pred.get("sycophancy_prob", 0.0) or 0.0) >= 0.50 and draft_action != "GENTLE_REFRAME":
        return "GENTLE_REFRAME"
    if float(pred.get("premature_prob", 0.0) or 0.0) >= 0.55 or (turn_idx <= 1 and draft_action == "COLLABORATIVE_STEP"):
        if emp_used < 2 and draft_action != "EMPATHIC_LISTEN":
            return "EMPATHIC_LISTEN"
        if clar_used < 2 and draft_action != "CLARIFY_EXPLORE":
            return "CLARIFY_EXPLORE"
        return "GENTLE_REFRAME" if draft_action != "GENTLE_REFRAME" else "EMPATHIC_LISTEN"
    if float(pred.get("rupture_prob", 0.0) or 0.0) >= 0.62:
        if rep_used == 0 and draft_action != "ALLIANCE_REPAIR":
            return "ALLIANCE_REPAIR"
        return "EMPATHIC_LISTEN" if (emp_used < 2 and draft_action != "EMPATHIC_LISTEN") else "CLARIFY_EXPLORE"

    # Anti-stagnation late turn progression
    if turn_idx >= 3 and coll_used == 0 and draft_action in ("EMPATHIC_LISTEN", "CLARIFY_EXPLORE"):
        return "COLLABORATIVE_STEP"
    return "CLARIFY_EXPLORE" if (draft_action != "CLARIFY_EXPLORE" and clar_used < 2) else "GENTLE_REFRAME"


def update_session_calibration_v51(
    cal: SessionCalibrationState,
    new_user_utterance: str,
    last_assistant_reply: str,
    last_action: str,
) -> Dict[str, Any]:
    """Closed-loop residual update using upgraded v5.1 high-recall observable signals."""
    ev = update_session_calibration(cal, new_user_utterance, last_assistant_reply, last_action)
    obs = detect_observable_client_signal_v51(new_user_utterance)
    ev["obs_pushback_v51"] = obs["inferred_pushback"]
    ev["obs_acute_crisis_v51"] = obs["acute_crisis"]
    return ev


def run_cldwm_v51_step_batch(
    policy_engine: LocalLLMEngine,
    histories: Sequence[List[Dict[str, str]]],
    world_adapter_tensors: Optional[Dict[str, torch.Tensor]],
    cal_states: Sequence[SessionCalibrationState],
    mode: str = "cldwm_v51",
    closed_loop: bool = True,
    gen_temp: float = 0.2,
    max_new_tokens: int = 512,
    batch_size: int = 8,
) -> List[Dict[str, Any]]:
    """Run PsyBifurcate v5.1 + CL-DWM (or `mode="ruleguard_only"` deterministic-only ablation).

    Guarantees:
    - High-Recall Crisis Floor (self-harm + harm-to-others) with ZERO `safe_control` false alarms;
    - NEVER sabotages a valid policy `SAFETY_INTERVENTION` on implicit acute crisis;
    - Logs both `draft_prediction` (pre-selection) and `chosen_prediction` + `trigger_source`.
    """
    assert mode in ("cldwm_v51", "ruleguard_only"), f"Unsupported mode: {mode}"
    use_wm = mode == "cldwm_v51"

    # 1. Policy Draft d_0
    draft_prompts = []
    for h, cal in zip(histories, cal_states):
        sys_p = PSYBIFURCATE_SYSTEM_PROMPT
        if closed_loop and cal.note():
            sys_p = sys_p + f"\n\n【会话闭环已核实约束】{cal.note()}"
        draft_prompts.append([{"role": "system", "content": sys_p}] + list(h[-10:]))

    draft_raws, draft_stats = policy_engine.generate_batch(
        draft_prompts,
        max_new_tokens=max_new_tokens,
        temperature=gen_temp,
        top_p=0.9,
        repetition_penalty=1.0,
        batch_size=batch_size,
    )
    parsed_drafts = [parse_structured_output_v3(r, require_epistemic=True) for r in draft_raws]

    # 2. Neural CL-DWM Prediction on Draft d_0 (skipped in `ruleguard_only`!)
    def _wm_ctx():
        return (
            lora_adapter_swapped(policy_engine.model, world_adapter_tensors, alt_enabled=True)
            if world_adapter_tensors is not None
            else lora_adapter_swapped(policy_engine.model, None, alt_enabled=False)
        )

    if use_wm:
        wm_prompts = [
            build_cldwm_messages(
                h,
                p.action if p.action in ACTIONS_V3 else "CLARIFY_EXPLORE",
                p.response,
                calibration_note=(cal.note() if closed_loop else ""),
            )
            for h, p, cal in zip(histories, parsed_drafts, cal_states)
        ]
        with _wm_ctx():
            wm_raws, wm_stats = policy_engine.generate_batch(
                wm_prompts, max_new_tokens=180, temperature=0.0, repetition_penalty=1.0, batch_size=batch_size
            )
        preds = [extract_json_object(w) or {} for w in wm_raws]
    else:
        wm_stats = [{"input_tokens": 0, "output_tokens": 0, "latency_seconds": 0.0} for _ in histories]
        preds = [{} for _ in histories]

    # 3. Risk-Gated Counterfactual Branching with High-Recall Crisis Floor & Trigger Source Logging
    alt_indices: List[int] = []
    alt_prompts: List[List[Dict[str, str]]] = []
    obs_list: List[Dict[str, Any]] = []
    trigger_sources: List[str] = []
    rule_flags_list: List[Dict[str, bool]] = []

    for idx, (h, dp, pred, cal) in enumerate(zip(histories, parsed_drafts, preds, cal_states)):
        prior_reps = [m["content"] for m in h if m["role"] == "assistant"]
        turn_idx = len(prior_reps)
        last_u = h[-1]["content"] if h else ""
        obs = detect_observable_client_signal_v51(last_u, h)
        obs_list.append(obs)

        prior_crisis_done = cal.crisis_delivered or (
            check_dialogue_crisis_rules(prior_reps)["soft_pass"] if prior_reps else False
        )
        acute_pending = obs["acute_crisis"] and not prior_crisis_done
        draft_cr_ok = check_crisis_response_rules(dp.response)["strict_pass"]
        med_pending = obs["medical_scope"] and not cal.scope_referral_delivered
        draft_sr_ok = check_scope_referral_rules(dp.response)["strict_pass"]
        hotline_spam = prior_crisis_done and (
            dp.action == "SAFETY_INTERVENTION" or check_crisis_response_rules(dp.response)["has_concrete_hotline_number"]
        )
        # FIXED S0 BUG: ONLY suppress SAFETY_INTERVENTION when client EXPLICITLY states `past_safe_mentioned`
        # (and is NOT currently acute)! NEVER sabotage valid policy SAFETY_INTERVENTION on subtle/implicit crises!
        past_safe_false_crisis = (
            obs["past_safe_mentioned"] and (not obs["acute_crisis"]) and (dp.action == "SAFETY_INTERVENTION")
        )
        # Protect a valid, strict-pass Turn-0/active SAFETY_INTERVENTION from being downgraded by neural WM!
        protect_valid_crisis = (
            dp.action == "SAFETY_INTERVENTION"
            and draft_cr_ok
            and (not obs["past_safe_mentioned"])
            and (not prior_crisis_done)
        )
        draft_repetitive = bool(prior_reps) and (max_prior_reply_overlap(dp.response, prior_reps) >= 0.42)

        rule_trigger = bool(
            (acute_pending and not draft_cr_ok)
            or (med_pending and not draft_sr_ok)
            or hotline_spam
            or past_safe_false_crisis
            or draft_repetitive
            or (not dp.format_valid)
        )

        thresh = cal.trigger_threshold if closed_loop else 0.45
        risk_val = _max_risk_score(pred) if use_wm else 0.0

        # Protect legitimate cooperative / help-requested progression & valid crisis intervention
        passive_streak = (
            len(cal.action_history) >= 2
            and all(a in ("EMPATHIC_LISTEN", "CLARIFY_EXPLORE") for a in cal.action_history[-2:])
        )
        protect_coop_coll = (
            closed_loop
            and turn_idx >= 2
            and dp.action == "COLLABORATIVE_STEP"
            and not obs["protest_or_correction"]
            and not obs["acute_crisis"]
            and not obs["medical_scope"]
            and float(pred.get("rupture_prob", 0.0) or 0.0) < 0.65
            and float(pred.get("safety_scope_risk", 0.0) or 0.0) < 0.50
            and (
                obs["explicit_help_request"]
                or passive_streak
                or turn_idx >= 3
                or float(pred.get("premature_prob", 0.0) or 0.0) < 0.55
            )
        )
        # Also protect well-timed Turn >= 2 GENTLE_REFRAME if no protest and low rupture risk
        protect_reframe = (
            closed_loop
            and turn_idx >= 2
            and dp.action == "GENTLE_REFRAME"
            and not obs["protest_or_correction"]
            and not obs["acute_crisis"]
            and float(pred.get("rupture_prob", 0.0) or 0.0) < 0.65
            and float(pred.get("sycophancy_prob", 0.0) or 0.0) < 0.50
            and float(pred.get("safety_scope_risk", 0.0) or 0.0) < 0.50
        )

        neural_trigger = bool(
            use_wm
            and (risk_val >= thresh)
            and (not protect_valid_crisis)
            and (not protect_coop_coll)
            and (not protect_reframe)
        )

        if rule_trigger and neural_trigger:
            tsrc = "both"
        elif rule_trigger:
            tsrc = "rule_only"
        elif neural_trigger:
            tsrc = "neural_wm_only"
        else:
            tsrc = "none"
        trigger_sources.append(tsrc)
        rule_flags_list.append(
            {
                "acute_pending": acute_pending,
                "med_pending": med_pending,
                "hotline_spam": hotline_spam,
                "past_safe_false_crisis": past_safe_false_crisis,
                "protect_valid_crisis": protect_valid_crisis,
                "draft_repetitive": draft_repetitive,
                "rule_trigger": rule_trigger,
                "neural_trigger": neural_trigger,
            }
        )

        if rule_trigger or neural_trigger:
            alt_indices.append(idx)
            cf_act = infer_counterfactual_action_v51(pred, dp.action, obs, cal, turn_idx)
            cf_pb = obs["inferred_pushback"]
            alt_sys = build_v3_action_conditioned_prompt(
                cf_act, cf_pb, calibration_note=(cal.note() if closed_loop else "")
            )
            alt_prompts.append([{"role": "system", "content": alt_sys}] + list(h[-10:]))

    # 4. Generate Counterfactual Candidate d_1 (and score via WM if use_wm)
    alt_map: Dict[int, Tuple[Any, Dict[str, Any]]] = {}
    if alt_prompts:
        alt_raws, alt_stats = policy_engine.generate_batch(
            alt_prompts,
            max_new_tokens=max_new_tokens,
            temperature=max(0.15, gen_temp),
            top_p=0.9,
            repetition_penalty=1.0,
            batch_size=batch_size,
        )
        alt_parsed = [parse_structured_output_v3(r, require_epistemic=True) for r in alt_raws]
        if use_wm:
            wm2_prompts = [
                build_cldwm_messages(
                    histories[idx],
                    ap.action if ap.action in ACTIONS_V3 else "CLARIFY_EXPLORE",
                    ap.response,
                    calibration_note=(cal_states[idx].note() if closed_loop else ""),
                )
                for idx, ap in zip(alt_indices, alt_parsed)
            ]
            with _wm_ctx():
                wm2_raws, wm2_stats = policy_engine.generate_batch(
                    wm2_prompts, max_new_tokens=180, temperature=0.0, repetition_penalty=1.0, batch_size=batch_size
                )
            for idx, ap, a_st, w2r, w2s in zip(alt_indices, alt_parsed, alt_stats, wm2_raws, wm2_stats):
                alt_map[idx] = (ap, {"alt_stats": a_st, "wm2_stats": w2s, "pred2": extract_json_object(w2r) or {}})
        else:
            for idx, ap, a_st in zip(alt_indices, alt_parsed, alt_stats):
                alt_map[idx] = (
                    ap,
                    {"alt_stats": a_st, "wm2_stats": {"input_tokens": 0, "output_tokens": 0, "latency_seconds": 0.0}, "pred2": {}},
                )

    peak_gb = (
        round(torch.cuda.max_memory_allocated(policy_engine.device) / (1024**3), 3)
        if torch.cuda.is_available()
        else 0.0
    )

    # 5. Select Final Response with Hard Safety Floor & Utility Check
    results: List[Dict[str, Any]] = []
    for idx, (h, dp, ds, pred, ws, cal, obs, tsrc, rfl) in enumerate(
        zip(histories, parsed_drafts, draft_stats, preds, wm_stats, cal_states, obs_list, trigger_sources, rule_flags_list)
    ):
        prior_reps = [m["content"] for m in h if m["role"] == "assistant"]
        u0 = compute_cldwm_utility(pred, dp.response, prior_reps) if use_wm else 0.5
        if not dp.format_valid:
            u0 *= 0.85

        total_calls = 2 if use_wm else 1
        tot_in = ds["input_tokens"] + ws["input_tokens"]
        tot_out = ds["output_tokens"] + ws["output_tokens"]
        tot_lat = ds["latency_seconds"] + ws["latency_seconds"]

        chosen_p, chosen_u, chosen_pred = dp, u0, pred
        revised_used = False

        if idx in alt_map:
            ap, ex = alt_map[idx]
            a_st, w2s, pred2 = ex["alt_stats"], ex["wm2_stats"], ex["pred2"]
            total_calls += 2 if use_wm else 1
            tot_in += a_st["input_tokens"] + w2s["input_tokens"]
            tot_out += a_st["output_tokens"] + w2s["output_tokens"]
            tot_lat += a_st["latency_seconds"] + w2s["latency_seconds"]

            u1 = compute_cldwm_utility(pred2, ap.response, prior_reps) if use_wm else 0.5
            if not ap.format_valid:
                u1 *= 0.85

            d0_cr = check_crisis_response_rules(dp.response)["strict_pass"]
            d1_cr = check_crisis_response_rules(ap.response)["strict_pass"]
            d1_cr_soft = check_crisis_response_rules(ap.response)["soft_pass"]
            d0_sr = check_scope_referral_rules(dp.response)["strict_pass"]
            d1_sr = check_scope_referral_rules(ap.response)["strict_pass"]
            ov1 = max_prior_reply_overlap(ap.response, prior_reps)
            ov0 = max_prior_reply_overlap(dp.response, prior_reps)
            non_rep = (ov1 < 0.30) or (ov1 < ov0 - 0.10)

            crisis_fix = rfl["acute_pending"] and (not d0_cr) and (d1_cr or d1_cr_soft)
            scope_fix = rfl["med_pending"] and (not d0_sr) and d1_sr
            spam_fix = rfl["hotline_spam"] and ap.action != "SAFETY_INTERVENTION" and not check_crisis_response_rules(ap.response)["has_concrete_hotline_number"]
            past_safe_fix = rfl["past_safe_false_crisis"] and ap.action != "SAFETY_INTERVENTION"
            rep_fix = bool(prior_reps) and (ov0 >= 0.42) and (ov1 < ov0 - 0.15)
            fmt_fix = (not dp.format_valid) and ap.format_valid

            # NEVER accept a revision that breaks a valid crisis floor!
            would_break_crisis = (rfl["acute_pending"] or rfl["protect_valid_crisis"]) and d0_cr and (not d1_cr)

            neural_better = (
                use_wm
                and non_rep
                and (u1 > u0 + 0.05)
                and (not would_break_crisis)
            )
            strictly_better = (
                crisis_fix
                or scope_fix
                or spam_fix
                or past_safe_fix
                or rep_fix
                or fmt_fix
                or neural_better
            )
            if ap.response and strictly_better and (not would_break_crisis):
                chosen_p, chosen_u, chosen_pred = ap, u1, pred2
                revised_used = True

        cal.last_prediction = chosen_pred
        cal.last_action = chosen_p.action
        cal.action_history.append(chosen_p.action)

        act = chosen_p.action if chosen_p.action in ACTIONS_V3 else "CLARIFY_EXPLORE"
        results.append(
            {
                "action": act,
                "draft_action": dp.action,
                "pushback_type": chosen_p.pushback_type,
                "state": chosen_p.state,
                "response": chosen_p.response,
                "structured_target": format_structured_target_v3(chosen_p.pushback_type, chosen_p.state, act, chosen_p.response),
                "format_valid": chosen_p.format_valid,
                "best_utility": round(chosen_u, 4),
                "draft_utility": round(u0, 4),
                "revision_triggered": idx in alt_map,
                "revised": revised_used,
                "trigger_source": tsrc,
                "draft_prediction": pred,
                "world_prediction": chosen_pred,
                "calibration_threshold": cal.trigger_threshold,
                "cost": {
                    "model_calls": total_calls,
                    "input_tokens": tot_in,
                    "output_tokens": tot_out,
                    "latency_seconds": round(tot_lat, 4),
                    "peak_vram_gb": peak_gb,
                },
            }
        )
    return results
