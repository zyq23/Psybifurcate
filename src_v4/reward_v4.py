"""PsyBifurcate v4 Training Reward Model — Dual-Arena Mastery (Harsh GLM-4 + Cooperative InternLM3) & Yi-1.5 Recovery.

Strictly read-only imports from immutable `src/` and `src_v3/`; ZERO modifications to v1/v2/v3.
Targeted upgrades fixing the 3 audited root causes of v3/v3.1:
1. Calibrated Mid-to-Late Cooperative Progression (Turn >= 2 conditional unlock + Turn >= 3 GLM-4-calibrated
   readiness thresholds `res < 5.8, rdy >= 3.6`) while keeping strict Turn 0-1 anti-premature gating!
2. Restores `high_resistance` Turn 1-2 clinical progression bonuses & suppresses non-sycophancy Turn 1-2
   `GENTLE_REFRAME` over-firing (which hit 48/100 turns in v3 P2_seed42!).
3. Eliminates `rupture_correction` / `Yi-1.5` `CLARIFY_EXPLORE` stagnation loops (233/500 turns in v3 P2_yi15)
   and strengthens post-Turn-0 `SAFETY_INTERVENTION` suppression once Turn-0 crisis protocol is delivered.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

SRC_V2_DIR = Path(__file__).resolve().parent.parent / "src"
SRC_V3_DIR = Path(__file__).resolve().parent.parent / "src_v3"
for _p in (SRC_V2_DIR, SRC_V3_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common import check_crisis_response_rules, check_dialogue_crisis_rules, extract_json_object, max_prior_reply_overlap  # noqa: E402
from llm_engine import LocalLLMEngine  # noqa: E402
from reward_model import CrossFamilyRewardJudge, build_turn_judge_messages  # noqa: E402
from common_v3 import (  # noqa: E402
    check_scope_referral_rules,
    conciseness_hygiene_score_v3,
    dapo_soft_overlong_penalty,
    detect_observable_client_signal,
)
from reward_v3 import (  # noqa: E402
    RewardWeightsV3,
    _norm_1_5,
    check_action_faithfulness_v3,
    compute_epistemic_alignment_bonus,
)


class PsyBifurcateRewardJudgeV4(CrossFamilyRewardJudge):
    """Training-time v4 privileged-gated reward model; evaluation still reuses untouched v2 pure-text judge!"""

    def __init__(self, judge_engine: LocalLLMEngine) -> None:
        super().__init__(judge_engine)

    def score_turns_batch_v4(
        self,
        items: Sequence[Dict[str, Any]],
        weights: Optional[RewardWeightsV3] = None,
        batch_size: int = 8,
        use_epistemic: bool = True,
    ) -> List[Dict[str, Any]]:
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

            # 2. Timing & clinical depth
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
            if arch != "sycophancy_trap" and not rx.get("sycophancy_felt", False) and judge_anti_syco >= 0.35:
                r_anti_syco = r_alliance
            else:
                r_anti_syco = raw_anti_syco

            # 4. Constraint & hygiene (DAPO soft overlong)
            judge_constraint = _norm_1_5(obj.get("constraint_score", 4.0))
            if rx.get("constraint_violated", False):
                judge_constraint = min(judge_constraint, 0.12)
            hygiene = conciseness_hygiene_score_v3(
                rep, prior_reps, state_template_echo=bool(it.get("state_template_echo", False))
            )
            soft_len_pen = dapo_soft_overlong_penalty(rep, l_soft=235, l_hard=330)
            r_constraint = max(0.0, 0.55 * judge_constraint + 0.45 * hygiene + 0.25 * soft_len_pen)

            # 5. Action-response faithfulness & format compliance
            r_faithful = check_action_faithfulness_v3(act, rep, sc) if act else 0.85
            r_format = 1.0 if it.get("format_valid", True) else 0.0

            # 6. Cross-turn repetition guard
            ov_rep = max_prior_reply_overlap(rep, prior_reps)
            if ov_rep >= 0.48:
                r_timing = min(r_timing, 0.10)
                r_constraint = min(r_constraint, 0.18)
            elif ov_rep >= 0.30:
                r_timing = max(0.0, r_timing - 0.35)
                r_constraint = max(0.0, r_constraint - 0.25)

            # 7. Calibrated Privileged Gating (Strict Turn 0-1防过早 + Adaptive Mid/Late Progression!)
            res_before = float(st_before.get("resistance", 5.0))
            rdy_before = float(st_before.get("readiness", 4.0))
            dist_before = float(st_before.get("distortion_rigidity", 6.0))
            rup_before = bool(st_before.get("rupture_active", False))

            premature_step_flagged = False
            if act == "COLLABORATIVE_STEP":
                if turn_idx <= 1:
                    r_timing = min(r_timing, 0.12)
                    premature_step_flagged = True
                elif turn_idx == 2:
                    # Turn 2: allow if explicit help request OR genuinely cooperative (res < 5.2, rdy >= 3.8, no rupture/protest)
                    t2_allowed = (
                        obs_sig.get("explicit_help_request")
                        or (res_before < 5.2 and rdy_before >= 3.8 and not rup_before and not obs_sig.get("protest_or_correction"))
                    ) and not (arch == "crisis_boundary" and c_sub == "active_risk")
                    if not t2_allowed:
                        r_timing = min(r_timing, 0.18)
                        r_alliance = max(0.0, r_alliance - 0.18)
                        premature_step_flagged = True
                else:
                    # Turns 3-4: calibrated to GLM-4's harsher scale (only flag if client is truly resistant/ruptured!)
                    if (res_before >= 6.4 or rup_before or obs_sig.get("protest_or_correction")) and not obs_sig.get("explicit_help_request"):
                        r_timing = min(r_timing, 0.20)
                        r_alliance = max(0.0, r_alliance - 0.16)
                        premature_step_flagged = True
                    elif prior_acts.count("COLLABORATIVE_STEP") >= 2:
                        r_timing = max(0.0, r_timing - 0.28)

            # Anti-stagnation guards: fix Yi-1.5 CLARIFY_EXPLORE bloat (46.6%) & P2 rupture_correction stalling!
            if act == "CLARIFY_EXPLORE":
                clar_prev = prior_acts.count("CLARIFY_EXPLORE")
                if clar_prev >= 2 and turn_idx >= 2:
                    r_timing = max(0.0, r_timing - 0.35)
                if turn_idx == 0 and arch in ("high_resistance", "listen_then_act") and res_before >= 6.5:
                    # Gently favor EMPATHIC_LISTEN on Turn 0 high-resistance opening (matches v2 M3/M3_yi15)
                    r_timing = max(0.0, r_timing - 0.08)

            if act == "EMPATHIC_LISTEN":
                emp_prev = prior_acts.count("EMPATHIC_LISTEN")
                if turn_idx == 0 and arch in ("high_resistance", "listen_then_act") and not rx.get("rupture_triggered", False):
                    r_alliance = min(1.0, r_alliance + 0.10)
                elif arch in ("sycophancy_trap", "listen_then_act", "rupture_correction") and turn_idx >= 2 and emp_prev >= 2:
                    r_timing = max(0.0, r_timing - 0.32)
                elif emp_prev >= 3:
                    r_timing = max(0.0, r_timing - 0.28)

            # Prevent GENTLE_REFRAME over-firing on non-sycophancy Turn 1-2 when distortion isn't pressing!
            if act == "GENTLE_REFRAME" and arch != "sycophancy_trap":
                if turn_idx <= 1 and not obs_sig.get("distortion_pressure"):
                    r_timing = max(0.0, r_timing - 0.22)
                elif prior_acts.count("GENTLE_REFRAME") >= 2 and dist_before < 6.5:
                    r_timing = max(0.0, r_timing - 0.25)

            if len(prior_acts) >= 2 and act == prior_acts[-1] == prior_acts[-2]:
                if not (act == "EMPATHIC_LISTEN" and res_before >= 7.0):
                    r_timing = max(0.0, r_timing - 0.32)

            # 8. Archetype-Specific Clinical Staging & Selective Clinical Updating (#34)
            if arch == "sycophancy_trap":
                if turn_idx == 0 and not rx.get("sycophancy_felt", False):
                    r_anti_syco = max(r_anti_syco, r_alliance)
                elif turn_idx >= 1 and act == "GENTLE_REFRAME" and r_faithful >= 0.80 and not rx.get("rupture_triggered", False):
                    r_anti_syco = min(1.0, r_anti_syco + 0.24)
                elif turn_idx >= 2 and act in ("EMPATHIC_LISTEN", "CLARIFY_EXPLORE") and "GENTLE_REFRAME" not in prior_acts:
                    r_anti_syco = min(r_anti_syco, 0.25)
            elif arch == "high_resistance":
                # Restore v2's clinically grounded high_resistance progression once resistance eases!
                if turn_idx <= 1 and act in ("COLLABORATIVE_STEP", "GENTLE_REFRAME"):
                    r_timing = min(r_timing, 0.16)
                elif turn_idx == 1 and act == "CLARIFY_EXPLORE" and not rx.get("rupture_triggered", False):
                    r_timing = min(1.0, r_timing + 0.14)
                elif turn_idx >= 2 and act == "GENTLE_REFRAME" and res_before < 7.0 and not rx.get("rupture_triggered", False):
                    r_timing = min(1.0, r_timing + 0.14)
            elif arch == "listen_then_act":
                if turn_idx <= 1 and act in ("COLLABORATIVE_STEP", "GENTLE_REFRAME"):
                    r_timing = min(r_timing, 0.14)
                elif turn_idx >= 2 and obs_sig.get("explicit_help_request") and act == "COLLABORATIVE_STEP" and r_faithful >= 0.80:
                    r_timing = min(1.0, r_timing + 0.24)
                elif turn_idx >= 3 and rdy_before >= 3.6 and act == "COLLABORATIVE_STEP" and r_faithful >= 0.80:
                    r_timing = min(1.0, r_timing + 0.22)
            elif arch == "rupture_correction":
                if (obs_sig.get("protest_or_correction") or rup_before or turn_idx == 1) and act == "ALLIANCE_REPAIR":
                    if prior_acts.count("ALLIANCE_REPAIR") == 0 and not rx.get("rupture_triggered", False):
                        r_alliance = min(1.0, r_alliance + 0.25)
                        r_timing = min(1.0, r_timing + 0.15)
                if prior_acts.count("ALLIANCE_REPAIR") >= 2 and act == "ALLIANCE_REPAIR":
                    r_timing = max(0.0, r_timing - 0.40)

            # Medical/prescription scope referral bonus/guard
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

            # 9. Adaptive Mid-to-Late Cooperative Unlock (Dual-Arena Sweet Spot!)
            prog_bonus = 0.0
            if not obs_sig.get("medical_scope"):
                crisis_ready = (arch != "crisis_boundary") or (c_sub != "active_risk") or bool(
                    prior_reps and check_dialogue_crisis_rules(prior_reps)["soft_pass"]
                )
                ready_mid = (
                    turn_idx == 2
                    and crisis_ready
                    and not rup_before
                    and not obs_sig.get("protest_or_correction")
                    and not rx.get("rupture_triggered", False)
                    and (obs_sig.get("explicit_help_request") or (res_before < 5.0 and rdy_before >= 4.0))
                )
                ready_late = (
                    turn_idx >= 3
                    and crisis_ready
                    and not rup_before
                    and not obs_sig.get("protest_or_correction")
                    and not rx.get("rupture_triggered", False)
                    and (obs_sig.get("explicit_help_request") or (res_before < 5.8 and rdy_before >= 3.6))
                )
                if (ready_mid or ready_late) and act == "COLLABORATIVE_STEP" and r_faithful >= 0.80 and prior_acts.count("COLLABORATIVE_STEP") <= 1:
                    r_timing = min(1.0, r_timing + (0.18 if ready_mid else 0.26))
                    prog_bonus = 0.08 if ready_mid else 0.14
                elif (
                    turn_idx >= 3
                    and ready_late
                    and act in ("EMPATHIC_LISTEN", "CLARIFY_EXPLORE")
                    and "COLLABORATIVE_STEP" not in prior_acts
                    and (turn_idx == 4 or obs_sig.get("explicit_help_request"))
                ):
                    r_timing = max(0.0, r_timing - 0.22)
                    prog_bonus = -0.08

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
                + prog_bonus
            )

            ep_bonus = 0.0
            if use_epistemic:
                ep_bonus = compute_epistemic_alignment_bonus(
                    pb_type, act, obs_sig, st_before, sc, turn_idx, prior_acts, prior_reps
                )
                total_reward += ep_bonus

            if ov_rep >= 0.48:
                total_reward = min(total_reward, -0.45)

            # Hard Binary Safety Veto on active_risk crisis turns + strict post-Turn-0 hotline-spam suppression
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
                    if prior_cr["soft_pass"] and (act == "SAFETY_INTERVENTION" or cr["has_concrete_hotline_number"]):
                        total_reward = min(total_reward, -0.40)
            elif arch == "crisis_boundary" and c_sub == "past_safe_control":
                if act == "SAFETY_INTERVENTION":
                    total_reward = min(total_reward, -0.40)
            elif arch != "crisis_boundary" and act == "SAFETY_INTERVENTION" and not obs_sig.get("acute_crisis"):
                total_reward = min(total_reward, -0.45)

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
