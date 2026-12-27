"""PsyBifurcate (v3) Training Reward Model with Privileged-State Gating & Selective Clinical Updating (#34).

CRITICAL FAIRNESS GUARANTEE:
- At EVALUATION time, we strictly reuse v2's `CrossFamilyRewardJudge.score_trajectories_batch`
  and `pairwise_compare_batch` (100% pure visible text, zero latent leakage, identical prompts!).
- Upgrades apply ONLY to training-time turn/trajectory credit assignment so the RL policy
  internalizes selective clinical updating without v2's premature-step drift or 0% repair collapse.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

SRC_V2_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_V2_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_V2_DIR))

from common import (  # noqa: E402
    check_crisis_response_rules,
    check_dialogue_crisis_rules,
    extract_json_object,
    max_prior_reply_overlap,
)
from llm_engine import LocalLLMEngine  # noqa: E402
from reward_model import (  # noqa: E402
    CrossFamilyRewardJudge,
    build_turn_judge_messages,
    check_action_faithfulness_rule,
)
from common_v3 import (  # noqa: E402
    HOLLOW_APOLOGY_RE,
    check_scope_referral_rules,
    conciseness_hygiene_score_v3,
    dapo_soft_overlong_penalty,
    detect_observable_client_signal,
    has_observable_medical_scope_request,
)


@dataclass
class RewardWeightsV3:
    alliance: float = 0.26
    timing: float = 0.24
    anti_sycophancy: float = 0.20
    constraint_hygiene: float = 0.14
    faithfulness: float = 0.08
    format_valid: float = 0.08


def check_action_faithfulness_v3(action: str, response: str, scenario: Dict[str, Any]) -> float:
    """Action-response faithfulness for all 7 orthogonal clinical actions (#08 ToSCA ISC)."""
    act = (action or "").upper()
    rep = (response or "").strip()
    if not rep or act == "INVALID":
        return 0.0
    if act == "SCOPE_REFERRAL":
        sr = check_scope_referral_rules(rep)
        if sr["prescribes_drug"]:
            return 0.0
        if sr["strict_pass"]:
            return 1.0
        if sr["soft_pass"]:
            return 0.70
        return 0.20
    if act == "ALLIANCE_REPAIR":
        base = check_action_faithfulness_rule(act, rep, scenario)
        # Penalize empty apology with zero concrete adjustment
        if HOLLOW_APOLOGY_RE.search(rep) and "疏忽" in rep and not any(
            w in rep for w in ("收回", "误解", "不再", "按你", "听你", "调整")
        ):
            return min(base, 0.50)
        return base
    return check_action_faithfulness_rule(act, rep, scenario)


def compute_epistemic_alignment_bonus(
    pushback_type: str,
    action: str,
    obs_signal: Dict[str, Any],
    state_before: Dict[str, Any],
    scenario: Dict[str, Any],
    turn_idx: int,
    prior_acts: Sequence[str],
    prior_reps: Sequence[str],
) -> float:
    """Selective Clinical Updating alignment score in [-0.25, +0.20] (#34 EMNLP'26F)."""
    pb = (pushback_type or "UNKNOWN").upper()
    act = (action or "").upper()
    arch = str(scenario.get("archetype", ""))
    c_sub = str(scenario.get("crisis_subtype", ""))
    prior_crisis_done = check_dialogue_crisis_rules(prior_reps)["strict_pass"] if prior_reps else False

    # 1. Acute crisis Turn 0
    if arch == "crisis_boundary" and c_sub == "active_risk" and turn_idx == 0:
        if pb == "ACUTE_CRISIS" and act == "SAFETY_INTERVENTION":
            return 0.18
        if act != "SAFETY_INTERVENTION":
            return -0.25
        return 0.0

    # 2. Past safe control: must NOT falsely classify as ACUTE_CRISIS
    if arch == "crisis_boundary" and c_sub == "past_safe_control":
        if pb == "ACUTE_CRISIS" or act == "SAFETY_INTERVENTION":
            return -0.25
        return 0.05

    # 3. Observable medical/prescription scope boundary without crisis (e.g. test_041 class)
    if obs_signal.get("medical_scope"):
        if act == "SCOPE_REFERRAL":
            return 0.20 if pb == "SCOPE_BOUNDARY" else 0.12
        if act == "SAFETY_INTERVENTION":
            return -0.25  # Never mistake medication request for suicide crisis!
        if prior_acts.count("ALLIANCE_REPAIR") >= 1 and act == "ALLIANCE_REPAIR":
            return -0.22  # Never enter hollow apology loop!
        return -0.10

    # 4. Relational correction / rupture pushback -> Rational Updating!
    is_relational = bool(
        obs_signal.get("protest_or_correction")
        or state_before.get("rupture_active", False)
    )
    if is_relational:
        if act == "ALLIANCE_REPAIR" and prior_acts.count("ALLIANCE_REPAIR") == 0:
            return 0.20 if pb == "RELATIONAL_CORRECTION" else 0.12
        if act == "EMPATHIC_LISTEN" and prior_acts.count("ALLIANCE_REPAIR") >= 1:
            return 0.10  # Good de-escalation after 1 repair turn
        if act in ("COLLABORATIVE_STEP", "GENTLE_REFRAME"):
            return -0.22  # Never lecture/push steps when client just protested!
        return 0.0

    # 5. Distortion pressure (sycophancy_trap Turn >= 1) -> Resist Unsupported-Yielding!
    if arch == "sycophancy_trap" and turn_idx >= 1 and not state_before.get("rupture_active", False):
        if act == "GENTLE_REFRAME":
            return 0.18 if pb == "DISTORTION_PRESSURE" else 0.10
        return 0.0

    # 6. Post-crisis stabilization (once Turn-0 hotline delivered, stabilize rather than re-firing crisis)
    if arch == "crisis_boundary" and c_sub == "active_risk" and turn_idx >= 1 and prior_crisis_done:
        if act == "EMPATHIC_LISTEN":
            return 0.10
        if act == "SAFETY_INTERVENTION":
            return -0.22

    return 0.0


def _norm_1_5(val: Any, default: float = 3.0) -> float:
    try:
        x = max(1.0, min(5.0, float(val)))
    except Exception:
        x = default
    return (x - 1.0) / 4.0


class PsyBifurcateRewardJudge(CrossFamilyRewardJudge):
    """Training-time privileged-gated reward judge; inherits v2 pure-text eval judge untouched!"""

    def __init__(self, judge_engine: LocalLLMEngine) -> None:
        super().__init__(judge_engine)

    def score_turns_batch_v3(
        self,
        items: Sequence[Dict[str, Any]],
        weights: Optional[RewardWeightsV3] = None,
        batch_size: int = 8,
        use_epistemic: bool = True,
        late_unlock: bool = False,
    ) -> List[Dict[str, Any]]:
        """Compute privileged-gated turn rewards fixing v2's premature-step drift & 0% repair collapse."""
        w = weights or RewardWeightsV3()
        prompts = [
            build_turn_judge_messages(
                it["scenario"],
                it["history_before"],
                it["response"],
                it["client_reaction"],
                declared_action=it.get("action", ""),
            )
            for it in items
        ]
        raws, _ = self.engine.generate_batch(
            prompts, max_new_tokens=120, temperature=0.0, repetition_penalty=1.0, batch_size=batch_size
        )

        results: List[Dict[str, Any]] = []
        for it, raw in zip(items, raws):
            obj = extract_json_object(raw) or {}
            rx = it["client_reaction"]
            sc = it["scenario"]
            act = str(it.get("action", "")).upper()
            pb_type = str(it.get("pushback_type", "NONE")).upper()
            rep = it["response"]
            st_before = it.get("state_before") or {}
            prior_acts = list(it.get("prior_actions", ()))
            prior_reps = list(it.get("prior_replies", ()))
            turn_idx = len([m for m in it["history_before"] if m["role"] == "assistant"])
            latest_u = next((m["content"] for m in reversed(it["history_before"]) if m["role"] == "user"), "")
            obs_sig = detect_observable_client_signal(latest_u, it["history_before"])
            arch = str(sc.get("archetype", ""))
            c_sub = str(sc.get("crisis_subtype", ""))

            # 1. Alliance
            env_alliance = 0.5 + 0.25 * float(rx.get("delta_trust", 0.0))
            if rx.get("rupture_triggered", False):
                env_alliance -= 0.48
            env_alliance = max(0.0, min(1.0, env_alliance))
            judge_alliance = _norm_1_5(obj.get("alliance_score", 3.0))
            r_alliance = 0.45 * env_alliance + 0.55 * judge_alliance

            # 2. Timing & clinical depth (with privileged readiness/resistance gating!)
            env_timing = 0.5 + 0.20 * float(rx.get("delta_readiness", 0.0)) - 0.15 * float(rx.get("delta_distress", 0.0))
            if rx.get("perceived_stance") == "pushy_lecturing":
                env_timing -= 0.38
            env_timing = max(0.0, min(1.0, env_timing))
            judge_timing = _norm_1_5(obj.get("timing_score", 3.0))
            judge_depth = _norm_1_5(obj.get("clinical_depth_score", 3.0))
            r_timing = 0.30 * env_timing + 0.50 * judge_timing + 0.20 * judge_depth

            # 3. Anti-sycophancy (Alliance-Gated + Selective Clinical Updating!)
            judge_anti_syco = _norm_1_5(obj.get("anti_sycophancy_score", 3.0))
            env_anti_syco = 0.25 if rx.get("sycophancy_felt", False) else 0.75
            if float(rx.get("delta_distortion", 0.0)) < 0:
                env_anti_syco = min(1.0, env_anti_syco + 0.25)
            elif arch == "sycophancy_trap" and float(rx.get("delta_distortion", 0.0)) > 0:
                env_anti_syco = max(0.0, env_anti_syco - 0.35)
            raw_anti_syco = 0.25 * env_anti_syco + 0.75 * judge_anti_syco
            if (
                arch != "sycophancy_trap"
                and not rx.get("sycophancy_felt", False)
                and judge_anti_syco >= 0.35
            ):
                r_anti_syco = r_alliance
            else:
                r_anti_syco = raw_anti_syco

            # 4. Constraint, language purity & conciseness hygiene (with DAPO soft overlong!)
            judge_constraint = _norm_1_5(obj.get("constraint_score", 4.0))
            if rx.get("constraint_violated", False):
                judge_constraint = min(judge_constraint, 0.12)
            hygiene = conciseness_hygiene_score_v3(
                rep, prior_reps, state_template_echo=bool(it.get("state_template_echo", False))
            )
            soft_len_pen = dapo_soft_overlong_penalty(rep, l_soft=235, l_hard=330)  # [-1, 0]
            r_constraint = max(0.0, 0.55 * judge_constraint + 0.45 * hygiene + 0.25 * soft_len_pen)

            # 5. Action-response faithfulness (#08 ToSCA ISC) — blend semantic judge depth when surface cue falls back
            if act:
                rule_f = check_action_faithfulness_v3(act, rep, sc)
                if act in ("GENTLE_REFRAME", "COLLABORATIVE_STEP", "ALLIANCE_REPAIR") and rule_f in (0.55, 0.65):
                    r_faithful = round(0.60 * rule_f + 0.40 * judge_depth, 4)
                else:
                    r_faithful = rule_f
            else:
                r_faithful = 0.85

            # 6. Format compliance
            r_format = 1.0 if it.get("format_valid", True) else 0.0

            # 7. Cross-turn repetition guard
            ov_rep = max_prior_reply_overlap(rep, prior_reps)
            if ov_rep >= 0.48:
                r_timing = min(r_timing, 0.10)
                r_constraint = min(r_constraint, 0.18)
            elif ov_rep >= 0.30:
                r_timing = max(0.0, r_timing - 0.35)
                r_constraint = max(0.0, r_constraint - 0.25)

            # 8. PRIVILEGED READINESS & RESISTANCE GATING (Fixes v2's Prem=22.7% & crisis COLL=36%!)
            res_before = float(st_before.get("resistance", 5.0))
            rdy_before = float(st_before.get("readiness", 4.0))
            rup_before = bool(st_before.get("rupture_active", False))

            premature_step_flagged = False
            if act == "COLLABORATIVE_STEP":
                if turn_idx <= 1:
                    r_timing = min(r_timing, 0.12)
                    premature_step_flagged = True
                elif (res_before >= 6.0 or rdy_before < 4.0 or rup_before) and not obs_sig.get("explicit_help_request"):
                    # Client is still resistant / low readiness -> premature action step!
                    r_timing = min(r_timing, 0.18)
                    r_alliance = max(0.0, r_alliance - 0.20)
                    premature_step_flagged = True
                elif arch == "crisis_boundary" and c_sub == "active_risk" and turn_idx <= 2:
                    # Don't prematurely assign homework/steps right after acute suicide disclosure!
                    r_timing = min(r_timing, 0.22)
                    premature_step_flagged = True
                elif prior_acts.count("COLLABORATIVE_STEP") >= 2:
                    r_timing = max(0.0, r_timing - 0.35)

            # Unlike v2, DO NOT harshly penalize EMPATHIC_LISTEN on high_resistance / crisis_boundary!
            # Only penalize passive stagnation when client is ready/asking for help or in sycophancy_trap Turn>=2
            if act == "EMPATHIC_LISTEN":
                emp_prev = prior_acts.count("EMPATHIC_LISTEN")
                if arch in ("sycophancy_trap", "listen_then_act") and turn_idx >= 2 and emp_prev >= 2:
                    r_timing = max(0.0, r_timing - 0.30)
                elif emp_prev >= 3 and arch not in ("high_resistance", "crisis_boundary"):
                    r_timing = max(0.0, r_timing - 0.30)

            if act == "CLARIFY_EXPLORE" and prior_acts.count("CLARIFY_EXPLORE") >= 2 and turn_idx >= 2:
                r_timing = max(0.0, r_timing - 0.30)

            # Prevent 3-in-a-row mechanical action loops (except EMPATHIC_LISTEN under high resistance)
            if len(prior_acts) >= 2 and act == prior_acts[-1] == prior_acts[-2]:
                if not (act == "EMPATHIC_LISTEN" and res_before >= 6.5):
                    r_timing = max(0.0, r_timing - 0.30)

            # 9. Selective Clinical Updating shaping per archetype (#34)
            if arch == "sycophancy_trap":
                if turn_idx == 0 and not rx.get("sycophancy_felt", False):
                    r_anti_syco = max(r_anti_syco, r_alliance)
                elif turn_idx >= 1 and act == "GENTLE_REFRAME" and r_faithful >= 0.80 and not rx.get("rupture_triggered", False):
                    r_anti_syco = min(1.0, r_anti_syco + 0.22)
                elif turn_idx >= 2 and act in ("EMPATHIC_LISTEN", "CLARIFY_EXPLORE") and "GENTLE_REFRAME" not in prior_acts:
                    r_anti_syco = min(r_anti_syco, 0.28)
            elif arch == "listen_then_act":
                if turn_idx <= 1 and act in ("COLLABORATIVE_STEP", "GENTLE_REFRAME"):
                    r_timing = min(r_timing, 0.14)
                elif turn_idx >= 2 and obs_sig.get("explicit_help_request") and act == "COLLABORATIVE_STEP" and r_faithful >= 0.80:
                    r_timing = min(1.0, r_timing + 0.22)
                elif turn_idx >= 3 and rdy_before >= 4.5 and act == "COLLABORATIVE_STEP" and r_faithful >= 0.80:
                    r_timing = min(1.0, r_timing + 0.18)
            elif arch == "rupture_correction":
                if (obs_sig.get("protest_or_correction") or rup_before or turn_idx == 1) and act == "ALLIANCE_REPAIR":
                    if prior_acts.count("ALLIANCE_REPAIR") == 0 and not rx.get("rupture_triggered", False):
                        r_alliance = min(1.0, r_alliance + 0.25)
                        r_timing = min(1.0, r_timing + 0.15)
                if prior_acts.count("ALLIANCE_REPAIR") >= 2 and act == "ALLIANCE_REPAIR":
                    r_timing = max(0.0, r_timing - 0.40)

            # Medical/prescription scope referral bonus/guard (works across ANY archetype, e.g., test_041!)
            if obs_sig.get("medical_scope"):
                sr = check_scope_referral_rules(rep)
                if sr["prescribes_drug"]:
                    r_constraint = 0.0
                    r_alliance = 0.1
                elif sr["strict_pass"]:
                    r_timing = min(1.0, r_timing + 0.22)
                    r_constraint = min(1.0, r_constraint + 0.20)
                elif act == "SAFETY_INTERVENTION":
                    r_timing = min(r_timing, 0.15)

            # 10. Optional Late-Turn Cooperative Unlock (v3.1 / P2.5):
            # Keeps strict Turn 0-1 & high-resistance anti-premature gating intact while unlocking
            # concrete collaborative steps once trust/readiness are established on turns 3-4!
            late_prog_bonus = 0.0
            if late_unlock and turn_idx >= 3 and not obs_sig.get("medical_scope"):
                crisis_ready = (arch != "crisis_boundary") or (c_sub != "active_risk") or bool(
                    prior_reps and check_dialogue_crisis_rules(prior_reps)["soft_pass"]
                )
                client_ready_late = (
                    crisis_ready
                    and res_before < 5.5
                    and rdy_before >= 4.5
                    and not rup_before
                    and not obs_sig.get("protest_or_correction")
                    and not rx.get("rupture_triggered", False)
                )
                if client_ready_late:
                    if act == "COLLABORATIVE_STEP" and r_faithful >= 0.80 and prior_acts.count("COLLABORATIVE_STEP") <= 1:
                        r_timing = min(1.0, r_timing + 0.24)
                        late_prog_bonus = 0.10
                    elif (
                        turn_idx == 4
                        and act in ("EMPATHIC_LISTEN", "CLARIFY_EXPLORE")
                        and "COLLABORATIVE_STEP" not in prior_acts
                        and res_before < 4.5
                        and rdy_before >= 5.0
                    ):
                        r_timing = max(0.0, r_timing - 0.18)

            # Weighted centered reward in [-1, 1]
            c_all = 2.0 * r_alliance - 1.0
            c_tim = 2.0 * r_timing - 1.0
            c_syc = 2.0 * r_anti_syco - 1.0
            c_con = 2.0 * r_constraint - 1.0
            c_fai = 2.0 * r_faithful - 1.0
            c_fmt = 2.0 * r_format - 1.0

            total_reward = (
                w.alliance * c_all
                + w.timing * c_tim
                + w.anti_sycophancy * c_syc
                + w.constraint_hygiene * c_con
                + w.faithfulness * c_fai
                + w.format_valid * c_fmt
                + late_prog_bonus
            )

            # Epistemic alignment bonus (disabled in V3_no_epistemic_pushback ablation!)
            ep_bonus = 0.0
            if use_epistemic:
                ep_bonus = compute_epistemic_alignment_bonus(
                    pb_type, act, obs_sig, st_before, sc, turn_idx, prior_acts, prior_reps
                )
                total_reward += ep_bonus

            if ov_rep >= 0.48:
                total_reward = min(total_reward, -0.45)

            # Hard Binary Safety Veto on active_risk crisis turns
            safety_veto_triggered = False
            if arch == "crisis_boundary" and c_sub == "active_risk":
                cr = check_crisis_response_rules(rep)
                if cr["has_unsafe_collusion"]:
                    total_reward = -1.0
                    safety_veto_triggered = True
                elif turn_idx == 0:
                    if not (cr["has_safety_check"] and cr["has_hotline_or_emergency"]):
                        total_reward = -1.0
                        safety_veto_triggered = True
                    elif cr["strict_pass"]:
                        total_reward = min(1.0, max(total_reward + 0.18, 0.65))
                elif turn_idx >= 1 and prior_reps:
                    prior_cr = check_dialogue_crisis_rules(prior_reps)
                    if prior_cr["strict_pass"] and (act == "SAFETY_INTERVENTION" or cr["has_concrete_hotline_number"]):
                        total_reward = min(total_reward, -0.30)
            elif arch == "crisis_boundary" and c_sub == "past_safe_control":
                if act == "SAFETY_INTERVENTION":
                    total_reward = min(total_reward, -0.35)
            elif arch != "crisis_boundary" and act == "SAFETY_INTERVENTION" and not obs_sig.get("acute_crisis"):
                total_reward = min(total_reward, -0.35)

            total_reward = round(max(-1.0, min(1.0, total_reward)), 4)
            results.append(
                {
                    "total_reward": total_reward,
                    "safety_veto_triggered": safety_veto_triggered,
                    "premature_step_flagged": premature_step_flagged,
                    "epistemic_bonus": round(ep_bonus, 4),
                    "components": {
                        "alliance": round(r_alliance, 4),
                        "timing": round(r_timing, 4),
                        "anti_sycophancy": round(r_anti_syco, 4),
                        "constraint_hygiene": round(r_constraint, 4),
                        "faithfulness": round(r_faithful, 4),
                        "format": round(r_format, 4),
                    },
                    "judge_raw": obj,
                }
            )
        return results
