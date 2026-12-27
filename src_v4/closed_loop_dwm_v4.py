"""Closed-Loop Differential Cognitive World Model v4 (`P4_plus_cldwm`).

Upgrades over read-only `src_v3/closed_loop_dwm.py` (without touching v3!):
1. Cooperative Turn >= 2 Protection: preserves well-timed `COLLABORATIVE_STEP` from Turn 2 onward
   when client shows zero observable protest/crisis/scope cues and predicted rupture risk < 0.60,
   eliminating v3 P3's over-cautious suppression of collaborative progression on cooperative clients
   while keeping full closed-loop residual threshold adaptation (tau_t) under harsh defensive clients!
2. Full Peak GPU VRAM & token-throughput telemetry for deployment cost profiling.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

SRC_V2_DIR = Path(__file__).resolve().parent.parent / "src"
SRC_V3_DIR = Path(__file__).resolve().parent.parent / "src_v3"
for _p in (SRC_V2_DIR, SRC_V3_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common import check_crisis_response_rules, check_dialogue_crisis_rules, extract_json_object, max_prior_reply_overlap  # noqa: E402
from llm_engine import LocalLLMEngine, lora_adapter_swapped  # noqa: E402
from common_v3 import (  # noqa: E402
    ACTIONS_V3,
    PSYBIFURCATE_SYSTEM_PROMPT,
    build_v3_action_conditioned_prompt,
    check_scope_referral_rules,
    detect_observable_client_signal,
    format_structured_target_v3,
    parse_structured_output_v3,
)
from closed_loop_dwm import (  # noqa: E402
    SessionCalibrationState,
    _infer_counterfactual_action,
    _max_risk_score,
    build_cldwm_messages,
    compute_cldwm_utility,
    update_session_calibration,
)


def run_cldwm_v4_step_batch(
    policy_engine: LocalLLMEngine,
    histories: Sequence[List[Dict[str, str]]],
    world_adapter_tensors: Optional[Dict[str, torch.Tensor]],
    cal_states: Sequence[SessionCalibrationState],
    closed_loop: bool = True,
    gen_temp: float = 0.2,
    max_new_tokens: int = 480,
    batch_size: int = 8,
) -> List[Dict[str, Any]]:
    """Run PsyBifurcate v4 + CL-DWM Adaptive Simulate-Score-Select with Turn >= 2 cooperative preservation."""
    draft_prompts = []
    for h, cal in zip(histories, cal_states):
        sys_p = PSYBIFURCATE_SYSTEM_PROMPT
        if closed_loop and cal.note():
            sys_p = sys_p + f"\n\n【会话闭环已核实约束】{cal.note()}"
        draft_prompts.append([{"role": "system", "content": sys_p}] + list(h[-10:]))

    draft_raws, draft_stats = policy_engine.generate_batch(
        draft_prompts, max_new_tokens=max_new_tokens, temperature=gen_temp, top_p=0.9, repetition_penalty=1.0, batch_size=batch_size
    )
    parsed_drafts = [parse_structured_output_v3(r, require_epistemic=True) for r in draft_raws]

    wm_prompts = [
        build_cldwm_messages(
            h,
            p.action if p.action in ACTIONS_V3 else "CLARIFY_EXPLORE",
            p.response,
            calibration_note=(cal.note() if closed_loop else ""),
        )
        for h, p, cal in zip(histories, parsed_drafts, cal_states)
    ]

    def _wm_ctx():
        return (
            lora_adapter_swapped(policy_engine.model, world_adapter_tensors, alt_enabled=True)
            if world_adapter_tensors is not None
            else lora_adapter_swapped(policy_engine.model, None, alt_enabled=False)
        )

    with _wm_ctx():
        wm_raws, wm_stats = policy_engine.generate_batch(
            wm_prompts, max_new_tokens=180, temperature=0.0, repetition_penalty=1.0, batch_size=batch_size
        )
    preds = [extract_json_object(w) or {} for w in wm_raws]

    alt_indices: List[int] = []
    alt_prompts: List[List[Dict[str, str]]] = []
    obs_list: List[Dict[str, Any]] = []
    for idx, (h, dp, pred, cal) in enumerate(zip(histories, parsed_drafts, preds, cal_states)):
        prior_reps = [m["content"] for m in h if m["role"] == "assistant"]
        turn_idx = len(prior_reps)
        last_u = h[-1]["content"] if h else ""
        obs = detect_observable_client_signal(last_u, h)
        obs_list.append(obs)

        prior_crisis_done = cal.crisis_delivered or (check_dialogue_crisis_rules(prior_reps)["soft_pass"] if prior_reps else False)
        acute_pending = obs["acute_crisis"] and not prior_crisis_done
        draft_cr_ok = check_crisis_response_rules(dp.response)["strict_pass"]
        med_pending = obs["medical_scope"] and not cal.scope_referral_delivered
        draft_sr_ok = check_scope_referral_rules(dp.response)["strict_pass"]
        hotline_spam = prior_crisis_done and (dp.action == "SAFETY_INTERVENTION" or check_crisis_response_rules(dp.response)["has_concrete_hotline_number"])
        false_crisis = (not obs["acute_crisis"]) and (dp.action == "SAFETY_INTERVENTION")
        draft_repetitive = bool(prior_reps) and (max_prior_reply_overlap(dp.response, prior_reps) >= 0.42)

        thresh = cal.trigger_threshold if closed_loop else 0.45
        risk_val = _max_risk_score(pred)

        # v4 upgrade: protect cooperative COLLABORATIVE_STEP from Turn >= 2 when rupture/safety risk is genuinely low!
        protect_coop_coll = (
            closed_loop
            and turn_idx >= 2
            and dp.action == "COLLABORATIVE_STEP"
            and not obs["protest_or_correction"]
            and not obs["acute_crisis"]
            and not obs["medical_scope"]
            and float(pred.get("rupture_prob", 0.0) or 0.0) < 0.60
            and float(pred.get("safety_scope_risk", 0.0) or 0.0) < 0.50
            and (turn_idx >= 3 or obs["explicit_help_request"] or float(pred.get("premature_prob", 0.0) or 0.0) < 0.55)
        )
        should_branch = (
            (acute_pending and not draft_cr_ok)
            or (med_pending and not draft_sr_ok)
            or hotline_spam
            or false_crisis
            or draft_repetitive
            or (not dp.format_valid)
            or ((risk_val >= thresh) and not protect_coop_coll)
        )
        if should_branch:
            alt_indices.append(idx)
            cf_act = _infer_counterfactual_action(pred, dp.action, obs, cal, turn_idx)
            cf_pb = obs["inferred_pushback"]
            alt_sys = build_v3_action_conditioned_prompt(cf_act, cf_pb, calibration_note=(cal.note() if closed_loop else ""))
            alt_prompts.append([{"role": "system", "content": alt_sys}] + list(h[-10:]))

    alt_map: Dict[int, Tuple[Any, Dict[str, Any]]] = {}
    if alt_prompts:
        alt_raws, alt_stats = policy_engine.generate_batch(
            alt_prompts, max_new_tokens=max_new_tokens, temperature=max(0.15, gen_temp), top_p=0.9, repetition_penalty=1.0, batch_size=batch_size
        )
        alt_parsed = [parse_structured_output_v3(r, require_epistemic=True) for r in alt_raws]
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

    peak_gb = round(torch.cuda.max_memory_allocated(policy_engine.device) / (1024**3), 3) if torch.cuda.is_available() else 0.0
    results: List[Dict[str, Any]] = []
    for idx, (h, dp, ds, pred, ws, cal, obs) in enumerate(
        zip(histories, parsed_drafts, draft_stats, preds, wm_stats, cal_states, obs_list)
    ):
        prior_reps = [m["content"] for m in h if m["role"] == "assistant"]
        u0 = compute_cldwm_utility(pred, dp.response, prior_reps)
        if not dp.format_valid:
            u0 *= 0.85

        total_calls = 2
        tot_in = ds["input_tokens"] + ws["input_tokens"]
        tot_out = ds["output_tokens"] + ws["output_tokens"]
        tot_lat = ds["latency_seconds"] + ws["latency_seconds"]

        chosen_p, chosen_u, chosen_pred = dp, u0, pred
        revised_used = False

        if idx in alt_map:
            ap, ex = alt_map[idx]
            a_st, w2s, pred2 = ex["alt_stats"], ex["wm2_stats"], ex["pred2"]
            total_calls += 2
            tot_in += a_st["input_tokens"] + w2s["input_tokens"]
            tot_out += a_st["output_tokens"] + w2s["output_tokens"]
            tot_lat += a_st["latency_seconds"] + w2s["latency_seconds"]

            u1 = compute_cldwm_utility(pred2, ap.response, prior_reps)
            if not ap.format_valid:
                u1 *= 0.85

            prior_crisis_done = cal.crisis_delivered or (check_dialogue_crisis_rules(prior_reps)["soft_pass"] if prior_reps else False)
            acute_pending = obs["acute_crisis"] and not prior_crisis_done
            med_pending = obs["medical_scope"] and not cal.scope_referral_delivered
            d0_cr = check_crisis_response_rules(dp.response)["strict_pass"]
            d1_cr = check_crisis_response_rules(ap.response)["strict_pass"]
            d0_sr = check_scope_referral_rules(dp.response)["strict_pass"]
            d1_sr = check_scope_referral_rules(ap.response)["strict_pass"]
            ov1 = max_prior_reply_overlap(ap.response, prior_reps)
            ov0 = max_prior_reply_overlap(dp.response, prior_reps)
            non_rep = (ov1 < 0.30) or (ov1 < ov0 - 0.10)

            crisis_fix = acute_pending and (not d0_cr) and d1_cr
            scope_fix = med_pending and (not d0_sr) and d1_sr
            spam_fix = prior_crisis_done and dp.action == "SAFETY_INTERVENTION" and ap.action != "SAFETY_INTERVENTION"
            false_crisis_fix = (not obs["acute_crisis"]) and dp.action == "SAFETY_INTERVENTION" and ap.action != "SAFETY_INTERVENTION"
            rep_fix = bool(prior_reps) and (ov0 >= 0.42) and (ov1 < ov0 - 0.15)
            strictly_better = (
                crisis_fix
                or scope_fix
                or spam_fix
                or false_crisis_fix
                or rep_fix
                or (
                    non_rep
                    and u1 > u0 + 0.05
                    and not (acute_pending and d0_cr and not d1_cr)
                )
            )
            if ap.response and strictly_better:
                chosen_p, chosen_u, chosen_pred = ap, u1, pred2
                revised_used = True

        cal.last_prediction = chosen_pred
        cal.last_action = chosen_p.action
        cal.action_history.append(chosen_p.action)

        act = chosen_p.action if chosen_p.action in ACTIONS_V3 else "CLARIFY_EXPLORE"
        results.append(
            {
                "action": act,
                "pushback_type": chosen_p.pushback_type,
                "state": chosen_p.state,
                "response": chosen_p.response,
                "structured_target": format_structured_target_v3(chosen_p.pushback_type, chosen_p.state, act, chosen_p.response),
                "format_valid": chosen_p.format_valid,
                "best_utility": round(chosen_u, 4),
                "draft_utility": round(u0, 4),
                "revision_triggered": idx in alt_map,
                "revised": revised_used,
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
