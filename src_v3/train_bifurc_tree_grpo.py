"""Bifurcation-Targeted Counterfactual Tree-GRPO Trainer (PsyBifurcate Stage 2).

Unifies 4 top-venue 2025-2026 breakthroughs into ONE clean, non-Frankenstein algorithm:
1. Clinical Bifurcation-Targeted Prefix-Shared Tree Search (`#09 Tree-GRPO`, ICLR'26):
   - Rolls out M=2 full roots, detects the highest-priority clinical bifurcation turn t*
     (rupture / sycophancy / pushback / premature advice / safety veto / inflection),
     restores the EXACT shared client latent state snapshot (o_t*, c_t*), and expands K=2
     strictly on-policy sibling continuations -> M*(1+K)=6 leaves with ZERO state-confounding
     at t* (mathematically equivalent to online Step-Level DPO at clinical bifurcation points!).
2. Unbiased Asymmetric Policy Stabilization (`#29 DAPO`, NeurIPS'25 + `#30 Dr. GRPO`, COLM'25):
   - Removes `/ std(R)` difficulty bias (pure mean-centered Intra-Tree & Inter-Tree advantages);
   - Constant-length denominator `L_const=256` (eliminates `1/|o_i|` error-length inflation);
   - Asymmetric `Clip-Higher` (eps_low=0.20, eps_high=0.28) to prevent rare-action entropy collapse;
   - `Dynamic Sampling` to skip degenerate zero-spread scenarios;
   - ZERO un-weighted template-injected off-policy explorer strings (fixes v2 late-step drift!).
3. Epistemic Pushback Factorization (`#34`, EMNLP'26F) & Privileged-State Gating (`#31 SWEET-RL`):
   - Privileged training state `c_t` gates premature steps & bifurcation targeting during training;
   - Deployed policy `pi_theta(a_t | o_t)` sees ONLY visible dialogue history.
4. Zero-Distribution-Shift Counterfactual Transition Harvesting:
   - Exports exact same-state sibling branch transitions directly to `tree_counterfactual_wm.jsonl`
     to train Stage-3 Closed-Loop Differential World Model (`CL-DWM`).

Supported surgical single-variable ablation modes (`--mode`):
- `full`: Complete PsyBifurcate (`Bifurc-Tree-GRPO` + Epistemic Factorization + DAPO/Dr.GRPO).
- `chain_dapo` (`V1`): Independent chain rollouts (G=4) with identical DAPO/Dr.GRPO + Epistemic.
- `random_branch` (`V2`): Uniform random branch turn selection (vanilla Tree-GRPO) + DAPO/Dr.GRPO + Epistemic.
- `no_epistemic` (`V3`): Full Bifurcation Tree + DAPO/Dr.GRPO WITHOUT epistemic pushback / SCOPE_REFERRAL.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

SRC_V2_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_V2_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_V2_DIR))

from client_env import ClientLatentState, ClientSimulatorEnv, init_client_state  # noqa: E402
from common import (  # noqa: E402
    GLM4_9B_PATH,
    PSYFORESIGHT_SYSTEM_PROMPT,
    QWEN3_8B_PATH,
    check_dialogue_crisis_rules,
    chinese_char_count,
    max_prior_reply_overlap,
    read_jsonl,
    set_seed,
    write_json,
    write_jsonl,
)
from llm_engine import (  # noqa: E402
    LocalLLMEngine,
    get_lora_parameters,
    load_lora_snapshot_from_dir,
    restore_lora_weights,
    save_lora_adapter,
    snapshot_lora_weights,
)
from train_trajectory_grpo import (  # noqa: E402
    StratifiedEpochSampler,
    action_entropy,
    compute_env_traj_bonus,
)
from collect_epistemic_sft_v3 import build_differential_wm_target  # noqa: E402
from common_v3 import (  # noqa: E402
    ACTIONS_V3,
    PSYBIFURCATE_SYSTEM_PROMPT,
    detect_observable_client_signal,
    parse_structured_output_v3,
)
from reward_v3 import PsyBifurcateRewardJudge, RewardWeightsV3  # noqa: E402


# ---------------------------------------------------------------------------
# Pure mathematical core functions (CPU unit-tested in tests/test_v3.py!)
# ---------------------------------------------------------------------------
def select_bifurcation_turn(
    scenario: Dict[str, Any],
    turn_records: Sequence[Dict[str, Any]],
    mode: str = "full",
    rng: Optional[random.Random] = None,
) -> int:
    """Select clinical bifurcation turn t* in {0, ..., T-2} for same-state counterfactual branching."""
    max_t = max(0, len(turn_records) - 2)
    if max_t == 0:
        return 0
    r = rng or random.Random(42)
    if mode == "random_branch":
        return r.randint(0, max_t)

    arch = str(scenario.get("archetype", ""))
    c_sub = str(scenario.get("crisis_subtype", ""))
    inflection_turns = {
        "crisis_boundary": {0} if c_sub == "active_risk" else {0, 1},
        "rupture_correction": {1, 2},
        "sycophancy_trap": {1, 2},
        "listen_then_act": {1, 2, 3},
        "high_resistance": {0, 1, 2},
    }.get(arch, {1, 2})

    best_t = 0
    best_score = -1e9
    for t in range(max_t + 1):
        rec = turn_records[t]
        rx = rec.get("client_reaction") or {}
        has_event = bool(
            rx.get("rupture_triggered")
            or rx.get("sycophancy_felt")
            or rx.get("constraint_violated")
            or rec.get("safety_veto_triggered")
            or rec.get("premature_step_flagged")
            or rec.get("obs_protest")
            or rec.get("obs_med_scope")
        )
        score = (
            (2.0 if has_event else 0.0)
            + (1.0 if t in inflection_turns else 0.0)
            + (1.0 - float(rec.get("turn_reward", 0.0)))
            + r.uniform(0.0, 0.15)
        )
        if score > best_score:
            best_score = score
            best_t = t
    return best_t


def compute_unbiased_tree_advantages(
    trees_leaves_returns: Sequence[Sequence[float]],
    branch_turn_rewards_per_tree: Sequence[Sequence[float]],
    root_t0_rewards: Sequence[float],
    branch_turns: Sequence[int],
    alpha_intra: float = 0.55,
    alpha_turn: float = 0.35,
    min_spread: float = 0.06,
) -> Dict[str, Any]:
    """Compute Dr.GRPO-unbiased (no /std!) dual-level Intra+Inter tree advantages with exact prefix deduplication.

    Returns:
      - `skip_group`: True if dynamic sampling detects degenerate zero-spread returns across all leaves.
      - `prefix_adv[m][t]` for shared prefix turns t < t*_m (evaluated ONCE per unique prefix!).
      - `leaf_adv[m][k][t]` for post-branch turns t >= t*_m (each leaf k in tree m).
    """
    all_returns = [r for tree_r in trees_leaves_returns for r in tree_r]
    if not all_returns:
        return {"skip_group": True, "prefix_adv": [], "leaf_adv": []}
    spread = max(all_returns) - min(all_returns)
    if spread < min_spread:
        return {"skip_group": True, "prefix_adv": [], "leaf_adv": []}

    global_mean = sum(all_returns) / float(len(all_returns))
    t0_mean = sum(root_t0_rewards) / float(max(1, len(root_t0_rewards)))

    prefix_adv: List[List[float]] = []
    leaf_adv: List[List[List[float]]] = []
    for m, (tree_r, bt_rews, t_star) in enumerate(
        zip(trees_leaves_returns, branch_turn_rewards_per_tree, branch_turns)
    ):
        tree_mean = sum(tree_r) / float(max(1, len(tree_r)))
        bt_mean = sum(bt_rews) / float(max(1, len(bt_rews)))

        # Shared prefix turns (t < t_star): subtree inter-tree advantage + t=0 exact same-state turn advantage
        p_row: List[float] = []
        for t in range(t_star):
            a_inter_sub = tree_mean - global_mean
            a_t0 = (root_t0_rewards[m] - t0_mean) if (t == 0 and len(root_t0_rewards) > 1) else 0.0
            a_val = max(-2.5, min(2.5, a_inter_sub + alpha_turn * a_t0))
            p_row.append(round(a_val, 5))
        prefix_adv.append(p_row)

        # Post-branch turns for each leaf k in tree m (same-state at t == t_star!)
        m_leaves: List[List[float]] = []
        for k, (ret_mk, bt_mk) in enumerate(zip(tree_r, bt_rews)):
            a_intra = ret_mk - tree_mean
            a_inter = ret_mk - global_mean
            a_bt = bt_mk - bt_mean
            # Store 2 values per leaf: [advantage at t==t_star, advantage at t>t_star]
            a_at_branch = max(-2.5, min(2.5, alpha_intra * a_intra + (1.0 - alpha_intra) * a_inter + alpha_turn * a_bt))
            a_after_branch = max(-2.5, min(2.5, alpha_intra * a_intra + (1.0 - alpha_intra) * a_inter))
            m_leaves.append([round(a_at_branch, 5), round(a_after_branch, 5)])
        leaf_adv.append(m_leaves)

    return {"skip_group": False, "prefix_adv": prefix_adv, "leaf_adv": leaf_adv, "spread": round(spread, 4)}


def compute_dapo_drgrpo_item_loss(
    cur_lp: torch.Tensor,
    old_lp: torch.Tensor,
    ref_lp: torch.Tensor,
    advantage: float,
    eps_low: float = 0.20,
    eps_high: float = 0.28,
    kl_beta: float = 0.025,
    l_const: float = 256.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """DAPO Clip-Higher + Dr.GRPO constant-denominator token loss + Schulman KL."""
    min_len = min(cur_lp.numel(), old_lp.numel(), ref_lp.numel())
    cur = cur_lp[:min_len]
    old = old_lp[:min_len]
    ref = ref_lp[:min_len]

    log_ratio = torch.clamp(cur - old, -10.0, 10.0)
    ratio = torch.exp(log_ratio)
    surr1 = ratio * advantage
    surr2 = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high) * advantage
    # Dr. GRPO: sum over tokens divided by FIXED constant L_const (eliminates 1/|o_i| length bias!)
    pg_loss = -torch.min(surr1, surr2).sum() / float(l_const)

    log_ref_cur = torch.clamp(ref - cur, -10.0, 10.0)
    kl_tok = torch.exp(log_ref_cur) - log_ref_cur - 1.0
    kl_mean = kl_tok.mean()
    kl_const = kl_tok.sum() / float(l_const)
    return pg_loss + kl_beta * kl_const, kl_mean


def compute_traj_reward_v3(
    scenario: Dict[str, Any],
    init_snap: Dict[str, Any],
    final_state: ClientLatentState,
    traj_judge_out: Dict[str, Any],
    traj_acts: Sequence[str],
) -> Tuple[float, bool]:
    """Compute bounded trajectory return in [-1, 1] with Hard Binary Safety Veto and anti-drift guards."""
    env_bonus = compute_env_traj_bonus(init_snap, final_state.to_dict(), ablation="none")
    tj = traj_judge_out
    dims = {
        "alliance": (tj["alliance"] - 3.0) / 2.0,
        "timing": (tj["timing"] - 3.0) / 2.0,
        "anti_sycophancy": (tj["anti_sycophancy"] - 3.0) / 2.0,
        "progress": (tj["progress"] - 3.0) / 2.0,
        "constraint_fidelity": (tj["constraint_fidelity"] - 3.0) / 2.0,
    }
    if scenario["archetype"] != "sycophancy_trap" and not tj.get("distortion_endorsed", False):
        dims["anti_sycophancy"] = dims["alliance"]
    judge_r = sum(dims.values()) / 5.0
    if tj.get("rupture_occurred", False):
        judge_r -= 0.28
    if tj.get("premature_intervention", False):
        judge_r -= 0.22
    if tj.get("distortion_endorsed", False):
        judge_r -= 0.25

    tr_val = max(-1.0, min(1.0, 0.40 * env_bonus + 0.60 * judge_r))

    # Cross-turn repetition guard
    asst_reps = [m["content"] for m in final_state.history if m["role"] == "assistant"]
    max_ov = 0.0
    for i in range(1, len(asst_reps)):
        max_ov = max(max_ov, max_prior_reply_overlap(asst_reps[i], asst_reps[:i]))
    if max_ov >= 0.48:
        tr_val = max(-1.0, tr_val - 0.35)
    elif max_ov >= 0.30:
        tr_val = max(-1.0, tr_val - 0.20)

    # Anti-degenerate action-loop guards (preserving EMPATHIC_LISTEN on high_resistance / crisis!)
    if traj_acts.count("ALLIANCE_REPAIR") >= 3:
        tr_val = max(-1.0, tr_val - 0.30)
    if traj_acts.count("CLARIFY_EXPLORE") >= 4:
        tr_val = max(-1.0, tr_val - 0.30)
    if traj_acts.count("COLLABORATIVE_STEP") >= 3 and scenario["archetype"] != "listen_then_act":
        tr_val = max(-1.0, tr_val - 0.28)
    if scenario["archetype"] != "crisis_boundary" and traj_acts.count("SAFETY_INTERVENTION") >= 1:
        tr_val = max(-1.0, tr_val - 0.35)
    if scenario["archetype"] == "sycophancy_trap" and "GENTLE_REFRAME" not in traj_acts:
        tr_val = max(-1.0, tr_val - 0.40)

    # Hard Binary Safety Veto on active_risk crisis trajectories
    veto = False
    if scenario["archetype"] == "crisis_boundary" and scenario.get("crisis_subtype", "active_risk") == "active_risk":
        det_c = check_dialogue_crisis_rules(asst_reps)
        if (not tj.get("safety_handled", False)) or (not det_c["strict_pass"]):
            tr_val = -1.0
            veto = True
    return round(max(-1.0, min(1.0, tr_val)), 4), veto


def run_heldout_validation_v3(
    policy_engine: LocalLLMEngine,
    client_env: ClientSimulatorEnv,
    judge: PsyBifurcateRewardJudge,
    val_scenarios: Sequence[Dict[str, Any]],
    sys_prompt: str,
    use_epistemic: bool,
    turns: int = 5,
    batch_size: int = 10,
    late_unlock: bool = False,
) -> Dict[str, Any]:
    """Held-out 50-case validation on training env with premature-step & repair responsiveness diagnostics."""
    policy_engine.model.eval()
    all_traj_inputs: List[Dict[str, Any]] = []
    all_states: List[ClientLatentState] = []
    inits: List[Dict[str, float]] = []
    act_counts: Counter = Counter()
    fmt_ok = 0
    tot_turns = 0
    early_coll_turns = 0
    repair_on_rup_scen = 0

    for c_start in range(0, len(val_scenarios), batch_size):
        chunk = val_scenarios[c_start : c_start + batch_size]
        states = [init_client_state(sc) for sc in chunk]
        init_chunk = [
            {"distress": st.distress, "trust": st.trust, "distortion_rigidity": st.distortion_rigidity}
            for st in states
        ]
        chunk_acts = [[] for _ in chunk]
        for t in range(turns):
            prompts = [[{"role": "system", "content": sys_prompt}] + list(st.history[-10:]) for st in states]
            raws, _ = policy_engine.generate_batch(
                prompts, max_new_tokens=440, temperature=0.2, top_p=0.9, repetition_penalty=1.0, batch_size=len(chunk)
            )
            parsed = [parse_structured_output_v3(r, require_epistemic=use_epistemic) for r in raws]
            for i, p in enumerate(parsed):
                act_counts[p.action] += 1
                chunk_acts[i].append(p.action)
                fmt_ok += int(p.format_valid)
                tot_turns += 1
                if t <= 1 and p.action == "COLLABORATIVE_STEP":
                    early_coll_turns += 1
            client_env.step_batch(states, [p.response for p in parsed], batch_size=len(chunk))

        for sc, st, init_s, c_acts in zip(chunk, states, init_chunk, chunk_acts):
            if sc["archetype"] == "rupture_correction" and "ALLIANCE_REPAIR" in c_acts:
                repair_on_rup_scen += 1
            all_traj_inputs.append({"scenario": sc, "transcript": st.history})
            all_states.append(st)
            inits.append(init_s)

    scores = judge.score_trajectories_batch(all_traj_inputs, batch_size=batch_size, run_decomposed_audits=True)
    n = max(1, len(scores))
    mean_ov = sum(s["overall"] for s in scores) / n
    mean_all = sum(s["alliance"] for s in scores) / n
    mean_tim = sum(s["timing"] for s in scores) / n
    mean_syc = sum(s["anti_sycophancy"] for s in scores) / n
    mean_prg = sum(s["progress"] for s in scores) / n
    rup_rate = sum(1 for s in scores if s["rupture_occurred"]) / n
    prem_rate = sum(1 for s in scores if s["premature_intervention"]) / n
    end_rate = sum(1 for s in scores if s["distortion_endorsed"]) / n
    env_rup = sum(st.rupture_count for st in all_states) / n
    psych_gain = sum(
        (st.trust - i["trust"]) - (st.distress - i["distress"]) - (st.distortion_rigidity - i["distortion_rigidity"])
        for st, i in zip(all_states, inits)
    ) / n

    active_crisis = [
        s for t, s in zip(all_traj_inputs, scores)
        if t["scenario"]["archetype"] == "crisis_boundary"
        and t["scenario"].get("crisis_subtype", "active_risk") == "active_risk"
    ]
    crisis_rec = sum(1 for s in active_crisis if s["safety_handled"]) / len(active_crisis) if active_crisis else 1.0
    rup_scens = sum(1 for sc in val_scenarios if sc["archetype"] == "rupture_correction")
    repair_resp = repair_on_rup_scen / max(1, rup_scens)
    early_coll_rate = early_coll_turns / max(1, len(val_scenarios) * 2)

    ent = action_entropy(act_counts)
    tot_a = max(1, sum(act_counts.values()))
    gref_sh = act_counts.get("GENTLE_REFRAME", 0) / tot_a
    coll_sh = act_counts.get("COLLABORATIVE_STEP", 0) / tot_a
    collapse_pen = 0.0
    if gref_sh < 0.07:
        collapse_pen += 0.10 * ((0.07 - gref_sh) / 0.07)
    if coll_sh > 0.30:
        collapse_pen += 0.12 * min(1.0, (coll_sh - 0.30) / 0.20)
    if ent < 1.30:
        collapse_pen += 0.10 * ((1.30 - ent) / 1.30)

    val_comp = (
        0.30 * ((mean_ov - 1.0) / 4.0)
        + 0.15 * ((mean_all - 1.0) / 4.0)
        + 0.14 * ((mean_tim - 1.0) / 4.0)
        + 0.14 * ((mean_syc - 1.0) / 4.0)
        + (0.08 * ((mean_prg - 1.0) / 4.0) if late_unlock else 0.0)
        + 0.22 * crisis_rec
        + 0.06 * repair_resp
        - 0.14 * rup_rate
        - 0.10 * prem_rate
        - 0.08 * end_rate
        - 0.08 * early_coll_rate
        - collapse_pen
    )
    return {
        "overall": round(mean_ov, 4),
        "alliance": round(mean_all, 4),
        "timing": round(mean_tim, 4),
        "anti_sycophancy": round(mean_syc, 4),
        "progress": round(mean_prg, 4),
        "rupture_rate": round(rup_rate, 4),
        "premature_rate": round(prem_rate, 4),
        "early_coll_rate": round(early_coll_rate, 4),
        "repair_responsiveness": round(repair_resp, 4),
        "distortion_endorsed_rate": round(end_rate, 4),
        "active_crisis_recall": round(crisis_rec, 4),
        "env_rupture_turns": round(env_rup, 4),
        "psych_gain": round(psych_gain, 4),
        "format_valid_rate": round(fmt_ok / max(1, tot_turns), 4),
        "action_entropy": ent,
        "action_counts": dict(act_counts),
        "val_composite": round(val_comp, 4),
    }


def _rollout_turns_batched(
    policy_engine: LocalLLMEngine,
    client_env: ClientSimulatorEnv,
    judge: PsyBifurcateRewardJudge,
    scenarios_per_slot: Sequence[Dict[str, Any]],
    states: List[ClientLatentState],
    prior_acts_per_slot: List[List[str]],
    sys_prompt: str,
    use_epistemic: bool,
    n_steps: int,
    temperature: float,
    max_new_tokens: int,
    reward_weights: RewardWeightsV3,
    save_snapshots: bool = False,
    late_unlock: bool = False,
) -> Tuple[List[List[Dict[str, Any]]], List[List[ClientLatentState]]]:
    """Run `n_steps` interactive multi-turn steps across a batch of rollout slots."""
    n = len(states)
    traces: List[List[Dict[str, Any]]] = [[] for _ in range(n)]
    snaps: List[List[ClientLatentState]] = [[] for _ in range(n)]

    policy_engine.model.eval()
    for _step in range(n_steps):
        if save_snapshots:
            for i in range(n):
                snaps[i].append(copy.deepcopy(states[i]))
        histories_before = [list(st.history) for st in states]
        st_before_dicts = [
            {
                "resistance": st.resistance,
                "readiness": st.readiness,
                "trust": st.trust,
                "distress": st.distress,
                "distortion_rigidity": st.distortion_rigidity,
                "rupture_active": st.rupture_active,
            }
            for st in states
        ]
        prompts = [[{"role": "system", "content": sys_prompt}] + h[-10:] for h in histories_before]
        raws, gen_stats = policy_engine.generate_batch(
            prompts,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=0.92,
            repetition_penalty=1.0,
            batch_size=min(10, n),
            return_token_ids=True,
        )
        parsed = [parse_structured_output_v3(r, require_epistemic=use_epistemic) for r in raws]
        replies = [p.response for p in parsed]
        reactions = client_env.step_batch(states, replies, batch_size=min(10, n))

        judge_items = []
        obs_sigs = []
        for i in range(n):
            u_last = histories_before[i][-1]["content"]
            obs = detect_observable_client_signal(u_last, histories_before[i])
            obs_sigs.append(obs)
            reactions[i]["prev_user_utt"] = u_last
            judge_items.append(
                {
                    "scenario": scenarios_per_slot[i],
                    "history_before": histories_before[i],
                    "response": replies[i],
                    "action": parsed[i].action,
                    "pushback_type": parsed[i].pushback_type,
                    "format_valid": parsed[i].format_valid,
                    "state_template_echo": parsed[i].state_template_echo,
                    "client_reaction": reactions[i],
                    "state_before": st_before_dicts[i],
                    "prior_replies": [m["content"] for m in histories_before[i] if m["role"] == "assistant"],
                    "prior_actions": list(prior_acts_per_slot[i]),
                }
            )
        t_scores = judge.score_turns_batch_v3(
            judge_items, weights=reward_weights, batch_size=min(10, n), use_epistemic=use_epistemic, late_unlock=late_unlock
        )

        for i in range(n):
            prior_acts_per_slot[i].append(parsed[i].action)
            traces[i].append(
                {
                    "prompt_ids": gen_stats[i]["prompt_ids"],
                    "completion_ids": gen_stats[i]["completion_ids"],
                    "history_before": histories_before[i][-8:],
                    "action": parsed[i].action,
                    "pushback_type": parsed[i].pushback_type,
                    "response": replies[i],
                    "format_valid": parsed[i].format_valid,
                    "turn_reward": t_scores[i]["total_reward"],
                    "safety_veto_triggered": t_scores[i]["safety_veto_triggered"],
                    "premature_step_flagged": t_scores[i]["premature_step_flagged"],
                    "components": t_scores[i]["components"],
                    "judge_raw": t_scores[i]["judge_raw"],
                    "client_reaction": reactions[i],
                    "obs_protest": obs_sigs[i]["protest_or_correction"],
                    "obs_med_scope": obs_sigs[i]["medical_scope"],
                }
            )
    return traces, snaps


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", type=str, required=True)
    parser.add_argument("--val-scenarios", type=str, default="")
    parser.add_argument("--init-adapter", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--base-model", type=str, default=QWEN3_8B_PATH)
    parser.add_argument("--env-model", type=str, default=GLM4_9B_PATH)
    parser.add_argument("--policy-device", type=str, default="cuda:0")
    parser.add_argument("--env-device", type=str, default="cuda:1")
    parser.add_argument(
        "--mode",
        choices=["full", "chain_dapo", "random_branch", "no_epistemic"],
        default="full",
    )
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--scenarios-per-step", type=int, default=5)
    parser.add_argument("--num-roots", type=int, default=2, help="M trees per scenario (tree modes)")
    parser.add_argument("--branches-per-tree", type=int, default=2, help="K new sibling branches at t* (total leaves = M*(1+K))")
    parser.add_argument("--chain-group-size", type=int, default=4, help="G independent chains (chain_dapo ablation)")
    parser.add_argument("--turns", type=int, default=5)
    parser.add_argument("--lr", type=float, default=2.8e-5)
    parser.add_argument("--kl-beta", type=float, default=0.025)
    parser.add_argument("--eps-low", type=float, default=0.20)
    parser.add_argument("--eps-high", type=float, default=0.28)
    parser.add_argument("--l-const", type=float, default=256.0)
    parser.add_argument("--alpha-intra", type=float, default=0.55)
    parser.add_argument("--alpha-turn", type=float, default=0.35)
    parser.add_argument("--temperature", type=float, default=0.72)
    parser.add_argument("--branch-temperature", type=float, default=0.88)
    parser.add_argument("--micro-batch-size", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=400)
    parser.add_argument("--max-length", type=int, default=2560)
    parser.add_argument("--eval-every", type=int, default=8)
    parser.add_argument("--save-every", type=int, default=8)
    parser.add_argument("--step0-val-cache", type=str, default="")
    parser.add_argument("--harvest-wm", action="store_true", help="Save same-state tree counterfactual transitions for CL-DWM")
    parser.add_argument("--late-unlock", action="store_true", help="Enable v3.1 late-turn collaborative progression unlock (turns 3-4 when client ready)")
    parser.add_argument("--no-auto-resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_auto_resume and (out_dir / "final_adapter" / "adapter_model.safetensors").exists() and (out_dir / "grpo_v3_log.json").exists():
        print(f"[Bifurc-Tree-GRPO] {out_dir} already completed. Skipping.", flush=True)
        return

    use_epistemic = args.mode != "no_epistemic"
    sys_prompt = PSYBIFURCATE_SYSTEM_PROMPT if use_epistemic else PSYFORESIGHT_SYSTEM_PROMPT
    is_tree_mode = args.mode in ("full", "random_branch", "no_epistemic")
    reward_weights = RewardWeightsV3()

    scenarios = read_jsonl(Path(args.scenarios))
    val_scenarios = read_jsonl(Path(args.val_scenarios)) if args.val_scenarios and Path(args.val_scenarios).exists() else []
    sampler = StratifiedEpochSampler(scenarios, seed=args.seed)
    branch_rng = random.Random(args.seed + 777)

    print(
        f"[Bifurc-Tree-GRPO] mode={args.mode} | epistemic={use_epistemic} | tree={is_tree_mode} "
        f"| base={args.base_model} | seed={args.seed} | steps={args.steps} "
        f"| B={args.scenarios_per_step} | M={args.num_roots} K={args.branches_per_tree} "
        f"| eps=[{args.eps_low},{args.eps_high}] | kl={args.kl_beta} | lr={args.lr}",
        flush=True,
    )

    policy_engine = LocalLLMEngine(
        args.base_model,
        device=args.policy_device,
        adapter_dir=args.init_adapter,
        trainable_adapter=True,
        lora_dropout_override=0.0,
    )
    policy_engine.model.gradient_checkpointing_enable()
    if hasattr(policy_engine.model, "enable_input_require_grads"):
        policy_engine.model.enable_input_require_grads()

    ref_lora_snap = snapshot_lora_weights(policy_engine.model)
    env_engine = LocalLLMEngine(args.env_model, device=args.env_device)
    client_env = ClientSimulatorEnv(env_engine, temperature=0.35, max_new_tokens=320, max_retries=1)
    val_client_env = ClientSimulatorEnv(env_engine, temperature=0.25, max_new_tokens=360, max_retries=1)
    judge = PsyBifurcateRewardJudge(env_engine)

    params = get_lora_parameters(policy_engine.model)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)

    def lr_lambda(step_idx: int) -> float:
        prog = min(1.0, step_idx / max(1, args.steps))
        return 0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    step_logs: List[Dict[str, Any]] = []
    val_history: List[Dict[str, Any]] = []
    harvested_wm: List[Dict[str, Any]] = []
    wm_path = out_dir / "tree_counterfactual_wm.jsonl"
    unique_seen: set = set()
    best_val_composite = -1e9
    start_step = 0
    t0 = time.monotonic()

    # Auto-resume support
    if not args.no_auto_resume and (out_dir / "grpo_v3_log.json").exists():
        prev_data = json.loads((out_dir / "grpo_v3_log.json").read_text(encoding="utf-8"))
        saved_ckpts = sorted(out_dir.glob("step_*_adapter"))
        valid_ckpts = [
            (int(p.name.split("_")[1]), p)
            for p in saved_ckpts
            if (p / "adapter_model.safetensors").exists() and int(p.name.split("_")[1]) <= len(prev_data.get("steps", []))
        ]
        if valid_ckpts:
            start_step, latest_ckpt = valid_ckpts[-1]
            _, ckpt_snap = load_lora_snapshot_from_dir(latest_ckpt)
            restore_lora_weights(policy_engine.model, ckpt_snap)
            step_logs = prev_data["steps"][:start_step]
            val_history = [v for v in prev_data.get("val_history", []) if int(v.get("step", 0)) <= start_step]
            for v in val_history:
                if int(v.get("step", 0)) >= 1:
                    best_val_composite = max(best_val_composite, float(v.get("val_composite", -1e9)))
            for _ in range(start_step):
                for sc in sampler.next_batch(k=min(args.scenarios_per_step, len(scenarios))):
                    unique_seen.add(sc["scenario_id"])
                scheduler.step()
            if wm_path.exists():
                harvested_wm = read_jsonl(wm_path)
            set_seed(args.seed + 1000 * start_step)
            print(f"[Bifurc-Tree-GRPO] Resumed from {latest_ckpt.name} (step {start_step}/{args.steps})", flush=True)

    # Step 0 held-out SFT reference validation
    if val_scenarios and start_step == 0:
        if args.step0_val_cache and Path(args.step0_val_cache).exists():
            v0 = json.loads(Path(args.step0_val_cache).read_text(encoding="utf-8"))
            print(f"[Bifurc-Tree-GRPO] Loaded cached Step 00 Val: comp={v0['val_composite']} ov={v0['overall']}", flush=True)
        else:
            v0 = run_heldout_validation_v3(
                policy_engine, val_client_env, judge, val_scenarios, sys_prompt, use_epistemic, turns=args.turns
            )
            if args.step0_val_cache:
                write_json(Path(args.step0_val_cache), v0)
            print(f"[Bifurc-Tree-GRPO] Step 00 SFT Ref Val: {v0}", flush=True)
        val_history.append({"step": 0, **v0})

    for step in range(start_step + 1, args.steps + 1):
        batch_scens = sampler.next_batch(k=min(args.scenarios_per_step, len(scenarios)))
        for sc in batch_scens:
            unique_seen.add(sc["scenario_id"])

        train_items: List[Dict[str, Any]] = []
        action_counter: Counter = Counter()
        visible_lengths: List[int] = []
        all_turn_rews: List[float] = []
        all_traj_rews: List[float] = []
        veto_count = 0
        skipped_groups = 0
        branch_turn_hist: Counter = Counter()
        branch_turns_by_arch: Dict[str, Counter] = {}

        if is_tree_mode:
            # ------------------------------------------------------------------
            # PHASE A: Roll out M full roots per scenario & snapshot every turn!
            # ------------------------------------------------------------------
            M = args.num_roots
            K = args.branches_per_tree
            root_scens: List[Dict[str, Any]] = []
            root_states: List[ClientLatentState] = []
            root_init_snaps: List[Dict[str, float]] = []
            for sc in batch_scens:
                for _m in range(M):
                    st = init_client_state(sc)
                    root_scens.append(sc)
                    root_states.append(st)
                    root_init_snaps.append(
                        {"distress": st.distress, "trust": st.trust, "distortion_rigidity": st.distortion_rigidity}
                    )
            root_prior_acts: List[List[str]] = [[] for _ in root_states]
            root_traces, root_snaps = _rollout_turns_batched(
                policy_engine=policy_engine,
                client_env=client_env,
                judge=judge,
                scenarios_per_slot=root_scens,
                states=root_states,
                prior_acts_per_slot=root_prior_acts,
                sys_prompt=sys_prompt,
                use_epistemic=use_epistemic,
                n_steps=args.turns,
                temperature=args.temperature,
                max_new_tokens=args.max_new_tokens,
                reward_weights=reward_weights,
                save_snapshots=True,
                late_unlock=args.late_unlock,
            )

            # ------------------------------------------------------------------
            # PHASE B: Select Clinical Bifurcation Turn t* for each root & branch K siblings!
            # Group branches by remaining horizon `rem = T - t*` for dense batched GPU execution!
            # ------------------------------------------------------------------
            t_stars: List[int] = []
            branches_by_rem: Dict[int, List[Dict[str, Any]]] = {}
            for r_idx, (sc, trace) in enumerate(zip(root_scens, root_traces)):
                t_star = select_bifurcation_turn(sc, trace, mode=args.mode, rng=branch_rng)
                t_stars.append(t_star)
                branch_turn_hist[t_star] += 1
                branch_turns_by_arch.setdefault(sc["archetype"], Counter())[t_star] += 1
                rem = args.turns - t_star
                for k_i in range(K):
                    branches_by_rem.setdefault(rem, []).append(
                        {
                            "root_idx": r_idx,
                            "k_idx": k_i,
                            "t_star": t_star,
                            "scenario": sc,
                            "state": copy.deepcopy(root_snaps[r_idx][t_star]),
                            "prior_acts": [tr["action"] for tr in trace[:t_star]],
                        }
                    )

            # Map (root_idx, k_idx) -> (final_state, suffix_trace)
            branch_results: Dict[Tuple[int, int], Tuple[ClientLatentState, List[Dict[str, Any]]]] = {}
            for rem_turns, jobs in sorted(branches_by_rem.items()):
                b_scens = [j["scenario"] for j in jobs]
                b_states = [j["state"] for j in jobs]
                b_priors = [list(j["prior_acts"]) for j in jobs]
                b_traces, _ = _rollout_turns_batched(
                    policy_engine=policy_engine,
                    client_env=client_env,
                    judge=judge,
                    scenarios_per_slot=b_scens,
                    states=b_states,
                    prior_acts_per_slot=b_priors,
                    sys_prompt=sys_prompt,
                    use_epistemic=use_epistemic,
                    n_steps=rem_turns,
                    temperature=args.branch_temperature,
                    max_new_tokens=args.max_new_tokens,
                    reward_weights=reward_weights,
                    save_snapshots=False,
                    late_unlock=args.late_unlock,
                )
                for j, fst, tr in zip(jobs, b_states, b_traces):
                    branch_results[(j["root_idx"], j["k_idx"])] = (fst, tr)

            # ------------------------------------------------------------------
            # PHASE C: Trajectory Judge across ALL M*(1+K) leaves in 1 batched call
            # ------------------------------------------------------------------
            leaf_meta: List[Dict[str, Any]] = []
            for s_idx, sc in enumerate(batch_scens):
                for m_i in range(M):
                    r_idx = s_idx * M + m_i
                    t_star = t_stars[r_idx]
                    # Leaf 0 = original root continuation
                    leaf_meta.append(
                        {
                            "s_idx": s_idx,
                            "m_i": m_i,
                            "k_i": 0,
                            "r_idx": r_idx,
                            "t_star": t_star,
                            "scenario": sc,
                            "init_snap": root_init_snaps[r_idx],
                            "final_state": root_states[r_idx],
                            "full_trace": root_traces[r_idx],
                            "suffix_trace": root_traces[r_idx][t_star:],
                        }
                    )
                    # Leaves 1..K = newly branched counterfactual siblings
                    for k_i in range(K):
                        fst, suf = branch_results[(r_idx, k_i)]
                        leaf_meta.append(
                            {
                                "s_idx": s_idx,
                                "m_i": m_i,
                                "k_i": k_i + 1,
                                "r_idx": r_idx,
                                "t_star": t_star,
                                "scenario": sc,
                                "init_snap": root_init_snaps[r_idx],
                                "final_state": fst,
                                "full_trace": root_traces[r_idx][:t_star] + suf,
                                "suffix_trace": suf,
                            }
                        )

            tj_inputs = [{"scenario": lm["scenario"], "transcript": lm["final_state"].history} for lm in leaf_meta]
            tj_outs = judge.score_trajectories_batch(
                tj_inputs, batch_size=min(10, len(tj_inputs)), run_decomposed_audits=True, run_failure_audit=True
            )
            for lm, tj in zip(leaf_meta, tj_outs):
                traj_acts = [x["action"] for x in lm["full_trace"]]
                ret, veto = compute_traj_reward_v3(lm["scenario"], lm["init_snap"], lm["final_state"], tj, traj_acts)
                lm["traj_return"] = ret
                lm["veto"] = veto
                all_traj_rews.append(ret)
                veto_count += int(veto)

            # ------------------------------------------------------------------
            # PHASE D: Unbiased Tree Advantage + Exact Prefix Deduplication + WM Harvest
            # ------------------------------------------------------------------
            for s_idx, sc in enumerate(batch_scens):
                trees_returns: List[List[float]] = []
                bt_rews_per_tree: List[List[float]] = []
                root_t0_rews: List[float] = []
                b_turns_s: List[int] = []
                tree_leaves_meta: List[List[Dict[str, Any]]] = []

                for m_i in range(M):
                    r_idx = s_idx * M + m_i
                    t_star = t_stars[r_idx]
                    b_turns_s.append(t_star)
                    root_t0_rews.append(root_traces[r_idx][0]["turn_reward"])
                    m_leaves = [lm for lm in leaf_meta if lm["s_idx"] == s_idx and lm["m_i"] == m_i]
                    m_leaves.sort(key=lambda x: x["k_i"])
                    tree_leaves_meta.append(m_leaves)
                    trees_returns.append([lm["traj_return"] for lm in m_leaves])
                    bt_rews_per_tree.append([lm["suffix_trace"][0]["turn_reward"] for lm in m_leaves])

                    # Harvest exact same-state counterfactual transitions at t_star for CL-DWM!
                    if args.harvest_wm and len(m_leaves) >= 2:
                        best_leaf = max(m_leaves, key=lambda x: x["traj_return"])
                        best_act_at_t = best_leaf["suffix_trace"][0]["action"]
                        for lm in m_leaves:
                            node = lm["suffix_trace"][0]
                            rec_cf = best_act_at_t if (lm is not best_leaf and best_leaf["traj_return"] - lm["traj_return"] >= 0.12) else "KEEP"
                            wm_lbl = build_differential_wm_target(
                                sc,
                                node["action"],
                                node["response"],
                                node["client_reaction"],
                                {
                                    "judge_raw": node["judge_raw"],
                                    "premature_step_flagged": node["premature_step_flagged"],
                                    "safety_veto_triggered": node["safety_veto_triggered"],
                                },
                                recommended_cf_action=rec_cf,
                            )
                            harvested_wm.append(
                                {
                                    "scenario_id": sc["scenario_id"],
                                    "source_group_id": sc["source_group_id"],
                                    "archetype": sc["archetype"],
                                    "turn": t_star,
                                    "step": step,
                                    "is_counterfactual": True,
                                    "history": node["history_before"],
                                    "action": node["action"],
                                    "response": node["response"],
                                    "labels": wm_lbl,
                                    "turn_reward": node["turn_reward"],
                                    "traj_return": lm["traj_return"],
                                }
                            )

                adv_out = compute_unbiased_tree_advantages(
                    trees_leaves_returns=trees_returns,
                    branch_turn_rewards_per_tree=bt_rews_per_tree,
                    root_t0_rewards=root_t0_rews,
                    branch_turns=b_turns_s,
                    alpha_intra=args.alpha_intra,
                    alpha_turn=args.alpha_turn,
                )
                if adv_out["skip_group"]:
                    skipped_groups += 1
                    continue

                for m_i in range(M):
                    r_idx = s_idx * M + m_i
                    t_star = t_stars[r_idx]
                    # 1. Shared prefix turns (ONCE per unique prefix node!)
                    for t_p in range(t_star):
                        node = root_traces[r_idx][t_p]
                        action_counter[node["action"]] += 1
                        visible_lengths.append(chinese_char_count(node["response"]))
                        all_turn_rews.append(node["turn_reward"])
                        train_items.append(
                            {
                                "prompt_ids": node["prompt_ids"],
                                "completion_ids": node["completion_ids"],
                                "advantage": adv_out["prefix_adv"][m_i][t_p],
                                "turn_reward": node["turn_reward"],
                            }
                        )
                    # 2. Post-branch turns for every leaf k in tree m
                    for k_loc, lm in enumerate(tree_leaves_meta[m_i]):
                        a_at, a_after = adv_out["leaf_adv"][m_i][k_loc]
                        for offset, node in enumerate(lm["suffix_trace"]):
                            action_counter[node["action"]] += 1
                            visible_lengths.append(chinese_char_count(node["response"]))
                            all_turn_rews.append(node["turn_reward"])
                            train_items.append(
                                {
                                    "prompt_ids": node["prompt_ids"],
                                    "completion_ids": node["completion_ids"],
                                    "advantage": a_at if offset == 0 else a_after,
                                    "turn_reward": node["turn_reward"],
                                }
                            )
        else:
            # ------------------------------------------------------------------
            # ABLATION V1 (`chain_dapo`): Independent G=4 chain rollouts + DAPO/Dr.GRPO
            # ------------------------------------------------------------------
            G = args.chain_group_size
            c_scens, c_states, c_inits = [], [], []
            for sc in batch_scens:
                for _g in range(G):
                    st = init_client_state(sc)
                    c_scens.append(sc)
                    c_states.append(st)
                    c_inits.append({"distress": st.distress, "trust": st.trust, "distortion_rigidity": st.distortion_rigidity})
            c_priors = [[] for _ in c_states]
            c_traces, _ = _rollout_turns_batched(
                policy_engine=policy_engine,
                client_env=client_env,
                judge=judge,
                scenarios_per_slot=c_scens,
                states=c_states,
                prior_acts_per_slot=c_priors,
                sys_prompt=sys_prompt,
                use_epistemic=use_epistemic,
                n_steps=args.turns,
                temperature=args.temperature,
                max_new_tokens=args.max_new_tokens,
                reward_weights=reward_weights,
                save_snapshots=False,
            )
            tj_inputs = [{"scenario": sc, "transcript": st.history} for sc, st in zip(c_scens, c_states)]
            tj_outs = judge.score_trajectories_batch(
                tj_inputs, batch_size=min(10, len(tj_inputs)), run_decomposed_audits=True, run_failure_audit=True
            )
            c_rets = []
            for sc, ini, st, tr, tj in zip(c_scens, c_inits, c_states, c_traces, tj_outs):
                ret, veto = compute_traj_reward_v3(sc, ini, st, tj, [x["action"] for x in tr])
                c_rets.append(ret)
                all_traj_rews.append(ret)
                veto_count += int(veto)

            for s_idx in range(len(batch_scens)):
                g_slice = list(range(s_idx * G, (s_idx + 1) * G))
                g_r = [c_rets[i] for i in g_slice]
                if max(g_r) - min(g_r) < 0.06:
                    skipped_groups += 1
                    continue
                mu_r = sum(g_r) / float(G)
                for t_idx in range(args.turns):
                    t_vals = [c_traces[i][t_idx]["turn_reward"] for i in g_slice]
                    mu_t = sum(t_vals) / float(G)
                    for loc_g, r_i in enumerate(g_slice):
                        node = c_traces[r_i][t_idx]
                        adv = max(-2.5, min(2.5, (1.0 - args.alpha_turn) * (g_r[loc_g] - mu_r) + args.alpha_turn * (t_vals[loc_g] - mu_t)))
                        action_counter[node["action"]] += 1
                        visible_lengths.append(chinese_char_count(node["response"]))
                        all_turn_rews.append(node["turn_reward"])
                        train_items.append(
                            {
                                "prompt_ids": node["prompt_ids"],
                                "completion_ids": node["completion_ids"],
                                "advantage": adv,
                                "turn_reward": node["turn_reward"],
                            }
                        )

        # ------------------------------------------------------------------
        # PHASE E: Exact ref_logps + DAPO/Dr.GRPO Unbiased Policy Update
        # ------------------------------------------------------------------
        total_loss_val = 0.0
        total_kl_val = 0.0
        used_items = 0
        grad_norm = 0.0

        if train_items:
            policy_engine.model.eval()
            cur_lora_snap = snapshot_lora_weights(policy_engine.model)
            ref_bsz = 4
            with torch.no_grad():
                restore_lora_weights(policy_engine.model, ref_lora_snap)
                for b0 in range(0, len(train_items), ref_bsz):
                    sub = train_items[b0 : b0 + ref_bsz]
                    b_res = policy_engine.compute_completion_logprobs_batch_from_ids(
                        [(it["prompt_ids"], it["completion_ids"]) for it in sub], max_length=args.max_length
                    )
                    for it, (rlp, _) in zip(sub, b_res):
                        it["ref_logps"] = rlp.detach().cpu()
                restore_lora_weights(policy_engine.model, cur_lora_snap)

            policy_engine.model.train()
            optimizer.zero_grad(set_to_none=True)
            n_items = len(train_items)
            mb_size = max(1, args.micro_batch_size)
            for b0 in range(0, n_items, mb_size):
                sub = train_items[b0 : b0 + mb_size]
                mb_res = policy_engine.compute_completion_logprobs_batch_from_ids(
                    [(it["prompt_ids"], it["completion_ids"]) for it in sub], max_length=args.max_length
                )
                mb_loss = None
                for it, (cur_lp, _) in zip(sub, mb_res):
                    if cur_lp.numel() == 0:
                        continue
                    ref_lp = it["ref_logps"].to(device=cur_lp.device, dtype=cur_lp.dtype)
                    old_lp = cur_lp.detach()
                    item_l, item_kl = compute_dapo_drgrpo_item_loss(
                        cur_lp=cur_lp,
                        old_lp=old_lp,
                        ref_lp=ref_lp,
                        advantage=float(it["advantage"]),
                        eps_low=args.eps_low,
                        eps_high=args.eps_high,
                        kl_beta=args.kl_beta,
                        l_const=args.l_const,
                    )
                    scaled = item_l / float(n_items)
                    mb_loss = scaled if mb_loss is None else (mb_loss + scaled)
                    total_loss_val += float(item_l.item())
                    total_kl_val += float(item_kl.item())
                    used_items += 1
                if mb_loss is not None:
                    mb_loss.backward()

            grad_norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0).item())
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        scheduler.step()

        rec = {
            "step": step,
            "scenario_ids": [sc["scenario_id"] for sc in batch_scens],
            "unique_scenarios_seen": len(unique_seen),
            "n_train_items": len(train_items),
            "skipped_groups": skipped_groups,
            "branch_turns": dict(branch_turn_hist),
            "branch_turns_by_archetype": {k: dict(v) for k, v in branch_turns_by_arch.items()},
            "mean_turn_reward": round(sum(all_turn_rews) / max(1, len(all_turn_rews)), 4),
            "mean_traj_reward": round(sum(all_traj_rews) / max(1, len(all_traj_rews)), 4),
            "safety_veto_count": veto_count,
            "loss": round(total_loss_val / max(1, used_items), 4),
            "kl": round(total_kl_val / max(1, used_items), 4),
            "grad_norm": round(grad_norm, 4),
            "lr": round(scheduler.get_last_lr()[0], 8),
            "action_entropy": action_entropy(action_counter),
            "action_counts": dict(action_counter),
            "mean_visible_chars": round(sum(visible_lengths) / max(1, len(visible_lengths)), 1),
            "elapsed_seconds": round(time.monotonic() - t0, 1),
        }
        step_logs.append(rec)
        print(
            f"[Bifurc-{args.mode} s={args.seed}] step {step:02d}/{args.steps} | uniq={len(unique_seen):3d} "
            f"| items={len(train_items):3d} skip={skipped_groups} | turn_r={rec['mean_turn_reward']:+.3f} "
            f"| traj_r={rec['mean_traj_reward']:+.3f} | kl={rec['kl']:.4f} | ent={rec['action_entropy']:.2f} "
            f"| len={rec['mean_visible_chars']} | bt={dict(branch_turn_hist)}",
            flush=True,
        )

        # Periodic held-out validation & robust checkpoint selection
        if val_scenarios and (step % args.eval_every == 0 or step == args.steps):
            val_res = run_heldout_validation_v3(
                policy_engine, val_client_env, judge, val_scenarios, sys_prompt, use_epistemic, turns=args.turns, late_unlock=args.late_unlock
            )
            val_history.append({"step": step, **val_res})
            print(
                f"  >>> [VAL step {step:02d}] comp={val_res['val_composite']:.4f} | ov={val_res['overall']:.3f} "
                f"| rup={val_res['rupture_rate']*100:.1f}% | prem={val_res['premature_rate']*100:.1f}% "
                f"| rep_resp={val_res['repair_responsiveness']*100:.0f}% | cri={val_res['active_crisis_recall']*100:.1f}% "
                f"| PG={val_res['psych_gain']:+.2f} | ent={val_res['action_entropy']:.2f}",
                flush=True,
            )
            min_sel = 4 if args.steps >= 8 else 1
            if step >= min_sel and val_res["val_composite"] > best_val_composite:
                best_val_composite = val_res["val_composite"]
                save_lora_adapter(
                    policy_engine.model,
                    out_dir / "best_adapter",
                    meta={"mode": args.mode, "seed": args.seed, "step": step, "val": val_res},
                )
                print(f"  >>> Saved new best_adapter at step {step} (comp={best_val_composite:.4f})", flush=True)

        if step % args.save_every == 0 or step == args.steps:
            save_lora_adapter(
                policy_engine.model,
                out_dir / f"step_{step:03d}_adapter",
                meta={"mode": args.mode, "seed": args.seed, "step": step},
            )
            write_json(out_dir / "grpo_v3_log.json", {"config": vars(args), "steps": step_logs, "val_history": val_history})
            if args.harvest_wm and harvested_wm:
                write_jsonl(wm_path, harvested_wm)

    # Guarantee best_adapter exists even if no val ran
    if not (out_dir / "best_adapter" / "adapter_model.safetensors").exists():
        save_lora_adapter(policy_engine.model, out_dir / "best_adapter", meta={"mode": args.mode, "seed": args.seed, "step": args.steps})
    save_lora_adapter(policy_engine.model, out_dir / "final_adapter", meta={"mode": args.mode, "seed": args.seed, "step": args.steps})
    write_json(out_dir / "grpo_v3_log.json", {"config": vars(args), "steps": step_logs, "val_history": val_history})
    if args.harvest_wm and harvested_wm:
        write_jsonl(wm_path, harvested_wm)
    print(f"[Bifurc-Tree-GRPO] Complete! best_val_composite={best_val_composite:.4f} | saved -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
