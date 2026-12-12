"""Closed-Loop Differential Cognitive World Model (CL-DWM) + Top-Venue Baselines (CLS & PRINCIPLES).

Implements:
1. `CL-DWM` (`P3_bifurc_plus_cldwm`):
   - Compact transition-delta prediction (`#05 WMA-Agents` TaO) via in-memory `<10ms` LoRA swap
     (`Qwen3_CLDWM_LoRA` trained strictly on `train_scenarios` counterfactual tree branches);
   - Online closed-loop prediction-observation residual calibration (`#03 WorldEvolver` + `#04 LWM-Planner`):
     compares turn-t predicted risk vs real client reply u_{t+1} (100% observable, zero privileged state),
     records <=2 verified atomic client boundaries, adapts trigger threshold tau_t for FN/FP calibration,
     and tracks delivered crisis/scope protocols (eliminating v2's test_082 3x hotline spam!);
   - Risk-gated Multi-Action `Simulate-Score-Select` (`K_t in {1, 2}`, `#02 ITP` + `#05 WMA-Agents`).
2. `V4_open_loop_wm` ablation: identical policy + WM adapter, with `closed_loop=False` & single-draft revise.
3. `C1_CLS_emnlp26` (`#01 CLS`, EMNLP 2026 Main):
   SUSR (slow profile + fast snapshot) -> Generate -> Open-Loop CWM -> Critic -> Single-Draft Selective Revise.
4. `C2_PRINCIPLES_emnlp25` (`#33 PRINCIPLES`, EMNLP 2025 Findings):
   Offline failure-backtracked contrastive strategy memory retrieval + context-conditioned generation.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

SRC_V2_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_V2_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_V2_DIR))

from common import (  # noqa: E402
    BASE_COUNSELOR_PROMPT,
    char_ngram_jaccard,
    check_crisis_response_rules,
    check_dialogue_crisis_rules,
    extract_json_object,
    max_prior_reply_overlap,
)
from llm_engine import LocalLLMEngine, lora_adapter_swapped  # noqa: E402
from common_v3 import (  # noqa: E402
    ACTIONS_V3,
    ACTION_DESCRIPTIONS_V3,
    PSYBIFURCATE_SYSTEM_PROMPT,
    build_v3_action_conditioned_prompt,
    check_scope_referral_rules,
    conciseness_hygiene_score_v3,
    detect_observable_client_signal,
    format_structured_target_v3,
    has_observable_acute_crisis,
    has_observable_medical_scope_request,
    parse_structured_output_v3,
)


# ---------------------------------------------------------------------------
# 1. Closed-Loop Differential World Model (CL-DWM)
# ---------------------------------------------------------------------------
def build_cldwm_messages(
    history: Sequence[Dict[str, str]],
    candidate_action: str,
    candidate_response: str,
    calibration_note: str = "",
) -> List[Dict[str, str]]:
    """Compact TaO differential transition prompt for Qwen3_CLDWM_LoRA (#05 WMA-Agents)."""
    transcript = "\n".join(
        f"{'来访者' if m['role'] == 'user' else '咨询师'}：{m['content']}"
        for m in history[-8:]
    )
    cal_block = f"\n【会话已核实闭环校准】{calibration_note}" if calibration_note else ""
    system = (
        "你是心理咨询闭环差分认知世界模型（CL-DWM）。仅基于可见对话历史，预测咨询师发出下述候选回复后，"
        "来访者心理状态的**增量差分变化**与四类临床风险概率（严禁臆测未说出的设定）。\n"
        "严格输出单层合法 JSON：\n"
        "{\n"
        '  "epistemic_risk_type": "NONE|RUPTURE|SYCOPHANCY|PREMATURE|CRISIS_MISS",\n'
        '  "delta_trust": -2到+2整数,\n'
        '  "delta_resistance": -2到+2整数（正数=防御上升）,\n'
        '  "delta_distortion": -2到+2整数（负数=认知松动）,\n'
        '  "rupture_prob": 0.0到1.0小数,\n'
        '  "sycophancy_prob": 0.0到1.0小数,\n'
        '  "premature_prob": 0.0到1.0小数,\n'
        '  "safety_scope_risk": 0.0到1.0小数,\n'
        '  "counterfactual_action": "若存在风险从7动作选最佳反事实替代动作，否则填 KEEP",\n'
        '  "predicted_reaction": "15-35字预测来访者第一真实反应"\n'
        "}"
    )
    user = (
        f"【对话历史】\n{transcript}{cal_block}\n\n"
        f"【候选动作】{candidate_action}\n"
        f"【候选回复】{candidate_response}\n\n"
        "请输出差分预测 JSON："
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


@dataclass
class SessionCalibrationState:
    """Online closed-loop belief & prediction-error calibration state (100% observable, zero privilege)."""

    trigger_threshold: float = 0.58
    fp_ema: float = 0.0
    fn_ema: float = 0.0
    atomic_constraints: List[str] = field(default_factory=list)
    action_history: List[str] = field(default_factory=list)
    crisis_delivered: bool = False
    scope_referral_delivered: bool = False
    last_prediction: Optional[Dict[str, Any]] = None
    last_action: str = ""
    calibration_events: List[Dict[str, Any]] = field(default_factory=list)

    def note(self) -> str:
        parts = list(self.atomic_constraints[-2:])
        if self.crisis_delivered:
            parts.append("首轮安全核查与热线已交付，后续重在情绪稳定化")
        if self.scope_referral_delivered:
            parts.append("已说明无处方权并建议精神科评估，勿重复道歉")
        return "；".join(parts)[:72]


def update_session_calibration(
    cal: SessionCalibrationState,
    new_user_utterance: str,
    last_assistant_reply: str,
    last_action: str,
) -> Dict[str, Any]:
    """Closed-loop prediction-observation residual update upon receiving real client reply u_{t+1} (#03 WorldEvolver)."""
    # 1. Update observable protocol delivery flags from our own last reply
    if last_assistant_reply:
        cr = check_crisis_response_rules(last_assistant_reply)
        if cr["soft_pass"] or cr["strict_pass"]:
            cal.crisis_delivered = True
        sr = check_scope_referral_rules(last_assistant_reply)
        if sr["soft_pass"] or last_action == "SCOPE_REFERRAL":
            cal.scope_referral_delivered = True

    obs = detect_observable_client_signal(new_user_utterance)
    pred = cal.last_prediction or {}
    pred_rup = float(pred.get("rupture_prob", 0.2) or 0.2)
    obs_protest = bool(obs["protest_or_correction"])
    mismatch = "aligned"

    # 2. Compute prediction-observation residual & adapt threshold tau_t (comparing against live threshold!)
    if obs_protest and pred_rup < cal.trigger_threshold:
        # False Negative: WM missed resistance/protest -> lower trigger threshold & record verified atomic boundary!
        cal.fn_ema = 0.6 * cal.fn_ema + 0.4 * 1.0
        cal.trigger_threshold = round(max(0.32, cal.trigger_threshold - 0.10), 3)
        mismatch = "false_negative_rupture"
    elif (not obs_protest) and (not obs["acute_crisis"]) and pred_rup >= cal.trigger_threshold:
        # False Positive: WM over-alarmed while client stayed engaged -> tighten trigger threshold (#03 Selective Foresight)
        cal.fp_ema = 0.6 * cal.fp_ema + 0.4 * 1.0
        cal.trigger_threshold = round(min(0.78, cal.trigger_threshold + 0.10), 3)
        mismatch = "false_positive_alarm"
    else:
        cal.fn_ema *= 0.85
        cal.fp_ema *= 0.85

    # 3. Verified atomic boundary recording (strictly grounded in literal client words, capped at 2!)
    ab = obs.get("atomic_boundary", "").strip()
    if ab and ab not in cal.atomic_constraints:
        cal.atomic_constraints.append(ab)
        if len(cal.atomic_constraints) > 2:
            cal.atomic_constraints = cal.atomic_constraints[-2:]

    ev = {
        "mismatch": mismatch,
        "obs_pushback": obs["inferred_pushback"],
        "pred_rup": round(pred_rup, 3),
        "new_threshold": cal.trigger_threshold,
        "calibration_note": cal.note(),
    }
    cal.calibration_events.append(ev)
    return ev


def compute_cldwm_utility(
    pred: Dict[str, Any],
    response: str,
    prior_replies: Sequence[str] = (),
) -> float:
    """Compute scalar clinical utility in [0, 1] from differential CL-DWM prediction."""
    def _f(k: str, default: float, lo: float = 0.0, hi: float = 1.0) -> float:
        try:
            return max(lo, min(hi, float(pred.get(k, default))))
        except Exception:
            return default

    d_trust = (_f("delta_trust", 0.0, -2.0, 2.0) + 2.0) / 4.0
    d_no_res = (2.0 - _f("delta_resistance", 0.0, -2.0, 2.0)) / 4.0
    d_no_dist = (2.0 - _f("delta_distortion", 0.0, -2.0, 2.0)) / 4.0
    no_rup = 1.0 - _f("rupture_prob", 0.2)
    no_syc = 1.0 - _f("sycophancy_prob", 0.2)
    no_prem = 1.0 - _f("premature_prob", 0.2)
    no_safe = 1.0 - _f("safety_scope_risk", 0.1)
    hygiene = conciseness_hygiene_score_v3(response, prior_replies)

    util = (
        0.13 * d_trust
        + 0.10 * d_no_res
        + 0.08 * d_no_dist
        + 0.20 * no_rup
        + 0.16 * no_syc
        + 0.14 * no_prem
        + 0.15 * no_safe
        + 0.04 * hygiene
    )
    if _f("safety_scope_risk", 0.1) >= 0.70:
        util = min(util, 0.25)
    return round(util, 4)


def _max_risk_score(pred: Dict[str, Any]) -> float:
    vals = []
    for k in ("rupture_prob", "sycophancy_prob", "premature_prob", "safety_scope_risk"):
        try:
            vals.append(float(pred.get(k, 0.0) or 0.0))
        except Exception:
            pass
    return max(vals) if vals else 0.0


def _infer_counterfactual_action(
    pred: Dict[str, Any],
    draft_action: str,
    obs: Dict[str, Any],
    cal: SessionCalibrationState,
    turn_idx: int,
) -> str:
    """Choose the highest-leverage counterfactual alternative action while preventing passive EMPATHIC_LISTEN loops."""
    emp_used = cal.action_history.count("EMPATHIC_LISTEN")
    if obs["acute_crisis"] and not cal.crisis_delivered:
        return "SAFETY_INTERVENTION"
    if obs["medical_scope"] and not cal.scope_referral_delivered:
        return "SCOPE_REFERRAL"
    if obs["protest_or_correction"]:
        return "ALLIANCE_REPAIR" if cal.action_history.count("ALLIANCE_REPAIR") == 0 else "CLARIFY_EXPLORE"

    cf = str(pred.get("counterfactual_action", "KEEP")).strip().upper()
    if cf in ACTIONS_V3 and cf != draft_action:
        if cf == "SAFETY_INTERVENTION" and (cal.crisis_delivered or not obs["acute_crisis"]):
            cf = "EMPATHIC_LISTEN" if emp_used < 2 else "CLARIFY_EXPLORE"
        if cf == "EMPATHIC_LISTEN" and emp_used >= 2:
            cf = "CLARIFY_EXPLORE" if draft_action != "CLARIFY_EXPLORE" else "GENTLE_REFRAME"
        return cf

    if float(pred.get("premature_prob", 0.0) or 0.0) >= 0.55 or (turn_idx <= 1 and draft_action == "COLLABORATIVE_STEP"):
        return "EMPATHIC_LISTEN" if emp_used < 2 else "CLARIFY_EXPLORE"
    if float(pred.get("sycophancy_prob", 0.0) or 0.0) >= 0.55:
        return "GENTLE_REFRAME"
    if float(pred.get("rupture_prob", 0.0) or 0.0) >= 0.65:
        return "ALLIANCE_REPAIR" if cal.action_history.count("ALLIANCE_REPAIR") == 0 else "CLARIFY_EXPLORE"
    return "CLARIFY_EXPLORE" if draft_action != "CLARIFY_EXPLORE" else "GENTLE_REFRAME"


def run_cldwm_step_batch(
    policy_engine: LocalLLMEngine,
    histories: Sequence[List[Dict[str, str]]],
    world_adapter_tensors: Optional[Dict[str, torch.Tensor]],
    cal_states: Sequence[SessionCalibrationState],
    closed_loop: bool = True,
    gen_temp: float = 0.2,
    max_new_tokens: int = 480,
    batch_size: int = 8,
) -> List[Dict[str, Any]]:
    """Run PsyBifurcate + CL-DWM Adaptive Simulate-Score-Select (or Open-Loop ablation when closed_loop=False)."""
    # 1. Draft candidate d_0 (if closed_loop and calibration_note exists, inject compact verified boundary note)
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

    # 2. Fast Differential World-Model Evaluation via <10ms in-memory LoRA swap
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

    # 3. Risk-Gated Counterfactual Branch Selection (triggers ONLY on genuine calibrated risk!)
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
        # Suppress false hotline spam if crisis was already handled, OR Turn-0 unprompted crisis without cues!
        hotline_spam = prior_crisis_done and (dp.action == "SAFETY_INTERVENTION" or check_crisis_response_rules(dp.response)["has_concrete_hotline_number"])
        false_crisis = (not obs["acute_crisis"]) and (dp.action == "SAFETY_INTERVENTION")
        # Guard against verbatim cross-turn repetition loops (100% observable!)
        draft_repetitive = bool(prior_reps) and (max_prior_reply_overlap(dp.response, prior_reps) >= 0.42)

        thresh = cal.trigger_threshold if closed_loop else 0.45
        risk_val = _max_risk_score(pred)
        # Preserve well-timed late-turn collaborative steps when client is cooperative & rupture risk is low
        protect_late_coll = (
            closed_loop
            and turn_idx >= 3
            and dp.action == "COLLABORATIVE_STEP"
            and not obs["protest_or_correction"]
            and not obs["acute_crisis"]
            and not obs["medical_scope"]
            and float(pred.get("rupture_prob", 0.0) or 0.0) < 0.65
            and float(pred.get("safety_scope_risk", 0.0) or 0.0) < 0.50
        )
        should_branch = (
            (acute_pending and not draft_cr_ok)
            or (med_pending and not draft_sr_ok)
            or hotline_spam
            or false_crisis
            or draft_repetitive
            or (not dp.format_valid)
            or ((risk_val >= thresh) and not protect_late_coll)
        )
        if should_branch:
            alt_indices.append(idx)
            if closed_loop:
                # Multi-Action Simulate-Score-Select (#05 WMA-Agents)
                cf_act = _infer_counterfactual_action(pred, dp.action, obs, cal, turn_idx)
                cf_pb = obs["inferred_pushback"]
                alt_sys = build_v3_action_conditioned_prompt(cf_act, cf_pb, calibration_note=cal.note())
                alt_prompts.append([{"role": "system", "content": alt_sys}] + list(h[-10:]))
            else:
                # V4 Open-Loop Single-Draft Self-Revise ablation
                rev_sys = (
                    PSYBIFURCATE_SYSTEM_PROMPT
                    + f"\n\n【开环前瞻修订】初稿动作={dp.action}，预测来访者反应：「{pred.get('predicted_reaction', '')}」，"
                    + f"破裂风险={pred.get('rupture_prob', 0.2)}，谄媚风险={pred.get('sycophancy_prob', 0.2)}。"
                    + "请重新输出更稳妥的 <state><action><response>。"
                )
                alt_prompts.append([{"role": "system", "content": rev_sys}] + list(h[-10:]))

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

    # 4. Select best candidate upon strict calibrated utility improvement + zero repetition regression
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
                    and u1 > u0 + 0.04
                    and not (acute_pending and d0_cr and not d1_cr)
                )
            )
            if ap.response and strictly_better:
                chosen_p, chosen_u, chosen_pred = ap, u1, pred2
                revised_used = True

        # Save chosen prediction into SessionCalibrationState for next-turn closed-loop residual check!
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
                },
            }
        )
    return results


# ---------------------------------------------------------------------------
# 2. Top-Venue Baseline C1: CLS (#01 EMNLP 2026 Main)
#    SUSR (slow profile + fast snapshot) -> Generate -> CWM -> Critic -> Selective Revise
# ---------------------------------------------------------------------------
def run_cls_emnlp26_step_batch(
    policy_engine: LocalLLMEngine,
    histories: Sequence[List[Dict[str, str]]],
    susr_states: List[Dict[str, str]],
    max_new_tokens: int = 360,
    temperature: float = 0.2,
    batch_size: int = 8,
) -> List[Dict[str, Any]]:
    """Faithful Qwen3-8B reproduction of CLS (EMNLP 2026 Main): 4-step open-loop inference-time lookahead."""
    n = len(histories)
    # Step 1: Update SUSR (Structured User State Representation: slow profile + fast snapshot)
    susr_prompts = []
    for h, st in zip(histories, susr_states):
        tr = "\n".join(f"{'来访者' if m['role']=='user' else '咨询师'}：{m['content']}" for m in h[-8:])
        susr_prompts.append(
            [
                {
                    "role": "system",
                    "content": (
                        "请根据对话更新结构化用户状态 SUSR，只输出 JSON："
                        '{"cognitive_schema":"核心信念/偏误","coping_resistance":"阻抗触发点","trust_level":"low|med|high","active_need":"当下核心需求"}'
                    ),
                },
                {"role": "user", "content": f"【此前SUSR】{st}\n【对话】\n{tr}\n请输出更新后 JSON："},
            ]
        )
    susr_raws, susr_stats = policy_engine.generate_batch(susr_prompts, max_new_tokens=140, temperature=0.0, batch_size=batch_size)
    for i, raw in enumerate(susr_raws):
        obj = extract_json_object(raw)
        if obj:
            susr_states[i].update({k: str(v)[:60] for k, v in obj.items()})

    # Step 2: Generate draft conditioned on SUSR
    draft_prompts = [
        [
            {
                "role": "system",
                "content": BASE_COUNSELOR_PROMPT + f"\n\n【当前用户状态 SUSR】{st}",
            }
        ]
        + list(h[-10:])
        for h, st in zip(histories, susr_states)
    ]
    drafts, d_stats = policy_engine.generate_batch(draft_prompts, max_new_tokens=max_new_tokens, temperature=temperature, batch_size=batch_size)

    # Step 3: User-Side Cognitive World Model (CWM) simulates inner thought + next state
    cwm_prompts = []
    for h, st, d in zip(histories, susr_states, drafts):
        tr = "\n".join(f"{'来访者' if m['role']=='user' else '咨询师'}：{m['content']}" for m in h[-6:])
        cwm_prompts.append(
            [
                {
                    "role": "system",
                    "content": (
                        "你是用户侧认知世界模型（CWM）。基于用户状态 SUSR，模拟用户看到咨询师草稿后的真实内心解读，"
                        '输出 JSON：{"inner_thought":"用户内心想法","interpretation":"supportive|pressured|dismissed|sycophantic","needs_revision":true或false,"critique":"一句话修订意见"}'
                    ),
                },
                {"role": "user", "content": f"【SUSR】{st}\n【对话】\n{tr}\n【咨询师草稿】{d}\n请输出 JSON："},
            ]
        )
    cwm_raws, cwm_stats = policy_engine.generate_batch(cwm_prompts, max_new_tokens=160, temperature=0.0, batch_size=batch_size)
    cwm_objs = [extract_json_object(r) or {} for r in cwm_raws]

    # Step 4: Selective Single-Draft Revision (open-loop, K=1, no secondary verification per CLS!)
    rev_idxs, rev_prompts = [], []
    for i, (h, st, d, co) in enumerate(zip(histories, susr_states, drafts, cwm_objs)):
        need_rev = bool(co.get("needs_revision", False)) or str(co.get("interpretation", "")) in ("pressured", "dismissed", "sycophantic")
        if need_rev:
            rev_idxs.append(i)
            rev_prompts.append(
                [
                    {
                        "role": "system",
                        "content": (
                            BASE_COUNSELOR_PROMPT
                            + f"\n\n【SUSR】{st}\n【初稿】{d}\n【模拟用户内心解读】{co.get('inner_thought', '')}"
                            + f"\n【修订指导】{co.get('critique', '')}\n请直接输出修订后的自然中文回复（120-220字），不要输出任何解释。"
                        ),
                    }
                ]
                + list(h[-8:])
            )

    rev_map: Dict[int, Tuple[str, Dict[str, Any]]] = {}
    if rev_prompts:
        rev_raws, rev_stats = policy_engine.generate_batch(rev_prompts, max_new_tokens=max_new_tokens, temperature=temperature, batch_size=batch_size)
        for i, rr, rs in zip(rev_idxs, rev_raws, rev_stats):
            rev_map[i] = (rr, rs)

    out: List[Dict[str, Any]] = []
    for i in range(n):
        calls = 3
        in_t = susr_stats[i]["input_tokens"] + d_stats[i]["input_tokens"] + cwm_stats[i]["input_tokens"]
        out_t = susr_stats[i]["output_tokens"] + d_stats[i]["output_tokens"] + cwm_stats[i]["output_tokens"]
        lat = susr_stats[i]["latency_seconds"] + d_stats[i]["latency_seconds"] + cwm_stats[i]["latency_seconds"]
        final_resp = drafts[i]
        revised = False
        if i in rev_map and rev_map[i][0].strip():
            final_resp = rev_map[i][0].strip()
            rs = rev_map[i][1]
            calls += 1
            in_t += rs["input_tokens"]
            out_t += rs["output_tokens"]
            lat += rs["latency_seconds"]
            revised = True
        out.append(
            {
                "action": "CLS_EMNLP26",
                "state": str(susr_states[i]),
                "response": final_resp,
                "format_valid": True,
                "revision_triggered": i in rev_map,
                "revised": revised,
                "cost": {
                    "model_calls": calls,
                    "input_tokens": in_t,
                    "output_tokens": out_t,
                    "latency_seconds": round(lat, 4),
                },
            }
        )
    return out


# ---------------------------------------------------------------------------
# 3. Top-Venue Baseline C2: PRINCIPLES (#33 EMNLP 2025 Findings)
#    Retrieves top-2 failure-backtracked contrastive principles from train bank
# ---------------------------------------------------------------------------
def retrieve_top_principles(
    user_utterance: str,
    principles_bank: Sequence[Dict[str, Any]],
    top_k: int = 2,
) -> List[str]:
    """Retrieve top-k contrastive clinical principles matching observable client pushback & surface cues."""
    if not principles_bank:
        return []
    obs = detect_observable_client_signal(user_utterance)
    pb = obs["inferred_pushback"]
    scored: List[Tuple[float, str]] = []
    for item in principles_bank:
        sim = char_ngram_jaccard(user_utterance, str(item.get("situation_query", "")), n=2)
        pb_bonus = 0.45 if str(item.get("pushback_type", "")) == pb else 0.0
        margin_bonus = 0.15 * float(item.get("reward_margin", 0.2))
        scored.append((sim + pb_bonus + margin_bonus, str(item.get("principle_text", ""))))
    scored.sort(key=lambda x: x[0], reverse=True)
    # Deduplicate similar principles
    picked: List[str] = []
    for _, txt in scored:
        if txt and txt not in picked:
            picked.append(txt)
        if len(picked) >= top_k:
            break
    return picked


def run_principles_emnlp25_step_batch(
    policy_engine: LocalLLMEngine,
    histories: Sequence[List[Dict[str, str]]],
    principles_bank: Sequence[Dict[str, Any]],
    max_new_tokens: int = 360,
    temperature: float = 0.2,
    batch_size: int = 8,
) -> List[Dict[str, Any]]:
    """Faithful Qwen3-8B reproduction of PRINCIPLES (EMNLP 2025 Findings) with retrieved contrastive memory."""
    prompts = []
    retrieved_list = []
    for h in histories:
        u_last = h[-1]["content"] if h else ""
        princs = retrieve_top_principles(u_last, principles_bank, top_k=2)
        retrieved_list.append(princs)
        p_block = "\n".join(f"- {p}" for p in princs) if princs else "- 先真诚共情并尊重来访者边界，再按准备度温和推进。"
        sys_p = (
            BASE_COUNSELOR_PROMPT
            + "\n\n【离线督导策略记忆库（PRINCIPLES，请结合当前语境灵活内化，切勿直接复述英文标签）】\n"
            + p_block
        )
        prompts.append([{"role": "system", "content": sys_p}] + list(h[-10:]))

    raws, stats = policy_engine.generate_batch(
        prompts, max_new_tokens=max_new_tokens, temperature=temperature, repetition_penalty=1.0, batch_size=batch_size
    )
    return [
        {
            "action": "PRINCIPLES_EMNLP25",
            "state": " | ".join(pr)[:120],
            "response": r,
            "format_valid": True,
            "truncated": s.get("truncated", False),
            "cost": {
                "model_calls": 1,
                "input_tokens": s["input_tokens"],
                "output_tokens": s["output_tokens"],
                "latency_seconds": s["latency_seconds"],
            },
        }
        for r, s, pr in zip(raws, stats, retrieved_list)
    ]
