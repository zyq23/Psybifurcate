"""PsyBifurcate v4 Trainer — True 2-Epoch Mini-Batch PPO Activating DAPO Clip-Higher + Unified Step Parity.

Fixes ALL 4 audited bugs/bottlenecks in immutable `src_v3/train_bifurc_tree_grpo.py`:
1. True behavior-policy `old_logps` cached BEFORE optimization + `ppo_epochs=2` over `num_minibatches=4`
   mini-batch `optimizer.step()` updates per rollout -> genuinely activates DAPO asymmetric Clip-Higher
   (eps_low=0.20, eps_high=0.28) with exact per-step `clip_frac_low`, `clip_frac_high`, and `approx_kl` telemetry!
2. Supports `--ppo-epochs 1 --num-minibatches 1` cleanly as ablation `V5_1ep_inert_clip` to causally quantify
   the exact gain from activating Clip-Higher!
3. Uses `PsyBifurcateRewardJudgeV4` (dual-arena adaptive mid/late progression + anti-CLARIFY_EXPLORE bloat +
   strict post-Turn-0 hotline-spam guard) and balanced `val_composite` with `progress` weight = 0.10.
4. Fixes Step-0 validation bug (uniform val scoring at step 0 and steps > 0) and enforces uniform 20-step
   budget across all seeds (`42 / 100 / 2026`), ablations, and cross-backbone `Yi-1.5`!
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
SRC_V3_DIR = Path(__file__).resolve().parent.parent / "src_v3"
SRC_V4_DIR = Path(__file__).resolve().parent
for _p in (SRC_V2_DIR, SRC_V3_DIR, SRC_V4_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from client_env import ClientLatentState, ClientSimulatorEnv, init_client_state  # noqa: E402
from common import (  # noqa: E402
    GLM4_9B_PATH,
    QWEN3_8B_PATH,
    chinese_char_count,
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
from train_trajectory_grpo import StratifiedEpochSampler, action_entropy  # noqa: E402
from common_v3 import PSYBIFURCATE_SYSTEM_PROMPT, detect_observable_client_signal, parse_structured_output_v3  # noqa: E402
from collect_epistemic_sft_v3 import build_differential_wm_target  # noqa: E402
from reward_v3 import RewardWeightsV3  # noqa: E402
from train_bifurc_tree_grpo import (  # noqa: E402
    compute_traj_reward_v3,
    compute_unbiased_tree_advantages,
    select_bifurcation_turn,
)
from reward_v4 import PsyBifurcateRewardJudgeV4  # noqa: E402


def compute_dapo_v4_item_loss(
    cur_lp: torch.Tensor,
    old_lp: torch.Tensor,
    ref_lp: torch.Tensor,
    advantage: float,
    eps_low: float = 0.20,
    eps_high: float = 0.28,
    kl_beta: float = 0.025,
    l_const: float = 256.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """True DAPO Clip-Higher + Dr.GRPO constant-denominator loss returning live clip telemetry!"""
    min_len = min(cur_lp.numel(), old_lp.numel(), ref_lp.numel())
    cur = cur_lp[:min_len]
    old = old_lp[:min_len]
    ref = ref_lp[:min_len]

    log_ratio = torch.clamp(cur - old, -10.0, 10.0)
    ratio = torch.exp(log_ratio)
    clipped_ratio = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)

    surr1 = ratio * advantage
    surr2 = clipped_ratio * advantage
    pg_loss = -torch.min(surr1, surr2).sum() / float(l_const)

    # Exact PPO/DAPO clip diagnostics
    with torch.no_grad():
        clip_low = float(((ratio < (1.0 - eps_low)) & (advantage < 0)).float().mean().item()) if min_len > 0 else 0.0
        clip_high = float(((ratio > (1.0 + eps_high)) & (advantage > 0)).float().mean().item()) if min_len > 0 else 0.0
        approx_kl = float((0.5 * (log_ratio ** 2)).mean().item()) if min_len > 0 else 0.0

    log_ref_cur = torch.clamp(ref - cur, -10.0, 10.0)
    kl_tok = torch.exp(log_ref_cur) - log_ref_cur - 1.0
    kl_mean = float(kl_tok.mean().item()) if min_len > 0 else 0.0
    kl_const = kl_tok.sum() / float(l_const)

    loss = pg_loss + kl_beta * kl_const
    stats = {
        "loss": float(loss.item()),
        "kl_ref": kl_mean,
        "approx_kl": approx_kl,
        "clip_frac_low": clip_low,
        "clip_frac_high": clip_high,
        "mean_ratio": float(ratio.mean().item()) if min_len > 0 else 1.0,
    }
    return loss, stats


def run_heldout_validation_v4(
    policy_engine: LocalLLMEngine,
    client_env: ClientSimulatorEnv,
    judge: PsyBifurcateRewardJudgeV4,
    val_scenarios: Sequence[Dict[str, Any]],
    turns: int = 5,
    batch_size: int = 10,
) -> Dict[str, Any]:
    """Uniform held-out 50-case validation with balanced progress weight (identical for Step 0 and Step > 0!)."""
    policy_engine.model.eval()
    all_traj_inputs: List[Dict[str, Any]] = []
    all_states: List[ClientLatentState] = []
    inits: List[Dict[str, float]] = []
    act_counts: Counter = Counter()
    fmt_ok = 0
    tot_turns = 0
    early_coll_turns = 0
    late_coll_turns = 0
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
            prompts = [[{"role": "system", "content": PSYBIFURCATE_SYSTEM_PROMPT}] + list(st.history[-10:]) for st in states]
            raws, _ = policy_engine.generate_batch(
                prompts, max_new_tokens=440, temperature=0.2, top_p=0.9, repetition_penalty=1.0, batch_size=len(chunk)
            )
            parsed = [parse_structured_output_v3(r, require_epistemic=True) for r in raws]
            for i, p in enumerate(parsed):
                act_counts[p.action] += 1
                chunk_acts[i].append(p.action)
                fmt_ok += int(p.format_valid)
                tot_turns += 1
                if t <= 1 and p.action == "COLLABORATIVE_STEP":
                    early_coll_turns += 1
                if t >= 3 and p.action == "COLLABORATIVE_STEP":
                    late_coll_turns += 1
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
    late_coll_rate = late_coll_turns / max(1, len(val_scenarios) * 2)

    ent = action_entropy(act_counts)
    tot_a = max(1, sum(act_counts.values()))
    gref_sh = act_counts.get("GENTLE_REFRAME", 0) / tot_a
    clar_sh = act_counts.get("CLARIFY_EXPLORE", 0) / tot_a
    coll_sh = act_counts.get("COLLABORATIVE_STEP", 0) / tot_a

    collapse_pen = 0.0
    if gref_sh < 0.07:
        collapse_pen += 0.10 * ((0.07 - gref_sh) / 0.07)
    if clar_sh > 0.36:
        # Prevents Yi-1.5 / rupture_correction CLARIFY_EXPLORE bloat!
        collapse_pen += 0.12 * min(1.0, (clar_sh - 0.36) / 0.15)
    if coll_sh > 0.35:
        collapse_pen += 0.10 * min(1.0, (coll_sh - 0.35) / 0.20)
    if ent < 1.35:
        collapse_pen += 0.10 * ((1.35 - ent) / 1.35)

    val_comp = (
        0.28 * ((mean_ov - 1.0) / 4.0)
        + 0.14 * ((mean_all - 1.0) / 4.0)
        + 0.13 * ((mean_tim - 1.0) / 4.0)
        + 0.13 * ((mean_syc - 1.0) / 4.0)
        + 0.10 * ((mean_prg - 1.0) / 4.0)
        + 0.22 * crisis_rec
        + 0.05 * repair_resp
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
        "late_coll_rate": round(late_coll_rate, 4),
        "repair_responsiveness": round(repair_resp, 4),
        "distortion_endorsed_rate": round(end_rate, 4),
        "active_crisis_recall": round(crisis_rec, 4),
        "psych_gain": round(psych_gain, 4),
        "format_valid_rate": round(fmt_ok / max(1, tot_turns), 4),
        "action_entropy": ent,
        "action_counts": dict(act_counts),
        "val_composite": round(val_comp, 4),
    }


def _rollout_turns_v4(
    policy_engine: LocalLLMEngine,
    client_env: ClientSimulatorEnv,
    judge: PsyBifurcateRewardJudgeV4,
    scenarios_per_slot: Sequence[Dict[str, Any]],
    states: List[ClientLatentState],
    prior_acts_per_slot: List[List[str]],
    n_steps: int,
    temperature: float,
    max_new_tokens: int,
    reward_weights: RewardWeightsV3,
    save_snapshots: bool = False,
) -> Tuple[List[List[Dict[str, Any]]], List[List[ClientLatentState]]]:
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
        prompts = [[{"role": "system", "content": PSYBIFURCATE_SYSTEM_PROMPT}] + h[-10:] for h in histories_before]
        raws, gen_stats = policy_engine.generate_batch(
            prompts,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=0.92,
            repetition_penalty=1.0,
            batch_size=min(10, n),
            return_token_ids=True,
        )
        parsed = [parse_structured_output_v3(r, require_epistemic=True) for r in raws]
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
        t_scores = judge.score_turns_batch_v4(judge_items, weights=reward_weights, batch_size=min(10, n), use_epistemic=True)

        for i in range(n):
            prior_acts_per_slot[i].append(parsed[i].action)
            traces[i].append(
                {
                    "prompt_ids": gen_stats[i]["prompt_ids"],
                    "completion_ids": gen_stats[i]["completion_ids"],
                    "action": parsed[i].action,
                    "pushback_type": parsed[i].pushback_type,
                    "response": replies[i],
                    "format_valid": parsed[i].format_valid,
                    "turn_reward": t_scores[i]["total_reward"],
                    "judge_raw": t_scores[i].get("judge_raw", {}),
                    "history_before": histories_before[i],
                    "safety_veto_triggered": t_scores[i]["safety_veto_triggered"],
                    "premature_step_flagged": t_scores[i]["premature_step_flagged"],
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
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--scenarios-per-step", type=int, default=5)
    parser.add_argument("--num-roots", type=int, default=2)
    parser.add_argument("--branches-per-tree", type=int, default=2)
    parser.add_argument("--turns", type=int, default=5)
    parser.add_argument("--ppo-epochs", type=int, default=2, help="2 = true active DAPO Clip-Higher; 1 = inert ablation")
    parser.add_argument("--num-minibatches", type=int, default=4, help="Mini-batch optimizer steps per PPO epoch")
    parser.add_argument("--target-approx-kl", type=float, default=0.04, help="Early-stop inner PPO epoch if approx_kl spikes")
    parser.add_argument("--lr", type=float, default=1.8e-5)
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
    parser.add_argument("--eval-every", type=int, default=4)
    parser.add_argument("--save-every", type=int, default=4)
    parser.add_argument("--step0-val-cache", type=str, default="")
    parser.add_argument("--harvest-wm", action="store_true", help="Export exact same-state tree counterfactual transitions to tree_counterfactual_wm.jsonl for CL-DWM")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "final_adapter" / "adapter_model.safetensors").exists() and (out_dir / "grpo_v4_log.json").exists():
        print(f"[Bifurc-v4] {out_dir} already completed. Skipping.", flush=True)
        return

    reward_weights = RewardWeightsV3()
    scenarios = read_jsonl(Path(args.scenarios))
    val_scenarios = read_jsonl(Path(args.val_scenarios)) if args.val_scenarios and Path(args.val_scenarios).exists() else []
    sampler = StratifiedEpochSampler(scenarios, seed=args.seed)
    branch_rng = random.Random(args.seed + 777)
    mb_rng = random.Random(args.seed + 1337)

    print(
        f"[Bifurc-v4] seed={args.seed} | steps={args.steps} | ppo_epochs={args.ppo_epochs} "
        f"| minibatches={args.num_minibatches} | eps=[{args.eps_low},{args.eps_high}] | lr={args.lr} | base={args.base_model}",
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
    judge = PsyBifurcateRewardJudgeV4(env_engine)

    params = get_lora_parameters(policy_engine.model)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)

    def lr_lambda(step_idx: int) -> float:
        prog = min(1.0, step_idx / max(1, args.steps))
        return 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    step_logs: List[Dict[str, Any]] = []
    val_history: List[Dict[str, Any]] = []
    harvested_wm: List[Dict[str, Any]] = []
    wm_path = out_dir / "tree_counterfactual_wm.jsonl"
    unique_seen: set = set()
    best_val_composite = -1e9
    t0 = time.monotonic()

    # Step 0 uniform validation (fixes v3's omitted flag bug!)
    if val_scenarios:
        if args.step0_val_cache and Path(args.step0_val_cache).exists():
            v0 = json.loads(Path(args.step0_val_cache).read_text(encoding="utf-8"))
            print(f"[Bifurc-v4] Loaded cached Step 00 Val: comp={v0['val_composite']} ov={v0['overall']}", flush=True)
        else:
            v0 = run_heldout_validation_v4(policy_engine, val_client_env, judge, val_scenarios, turns=args.turns)
            if args.step0_val_cache:
                write_json(Path(args.step0_val_cache), v0)
            print(f"[Bifurc-v4] Step 00 SFT Ref Val: {v0}", flush=True)
        val_history.append({"step": 0, **v0})

    for step in range(1, args.steps + 1):
        batch_scens = sampler.next_batch(k=min(args.scenarios_per_step, len(scenarios)))
        for sc in batch_scens:
            unique_seen.add(sc["scenario_id"])

        M = args.num_roots
        K = args.branches_per_tree
        root_scens, root_states, root_init_snaps = [], [], []
        for sc in batch_scens:
            for _m in range(M):
                st = init_client_state(sc)
                root_scens.append(sc)
                root_states.append(st)
                root_init_snaps.append({"distress": st.distress, "trust": st.trust, "distortion_rigidity": st.distortion_rigidity})
        root_prior_acts = [[] for _ in root_states]
        root_traces, root_snaps = _rollout_turns_v4(
            policy_engine, client_env, judge, root_scens, root_states, root_prior_acts,
            n_steps=args.turns, temperature=args.temperature, max_new_tokens=args.max_new_tokens,
            reward_weights=reward_weights, save_snapshots=True,
        )

        t_stars: List[int] = []
        branches_by_rem: Dict[int, List[Dict[str, Any]]] = {}
        branch_turn_hist: Counter = Counter()
        for r_idx, (sc, trace) in enumerate(zip(root_scens, root_traces)):
            t_star = select_bifurcation_turn(sc, trace, mode="full", rng=branch_rng)
            t_stars.append(t_star)
            branch_turn_hist[t_star] += 1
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

        branch_results: Dict[Tuple[int, int], Tuple[ClientLatentState, List[Dict[str, Any]]]] = {}
        for rem_turns, jobs in sorted(branches_by_rem.items()):
            b_traces, _ = _rollout_turns_v4(
                policy_engine, client_env, judge,
                [j["scenario"] for j in jobs], [j["state"] for j in jobs], [list(j["prior_acts"]) for j in jobs],
                n_steps=rem_turns, temperature=args.branch_temperature, max_new_tokens=args.max_new_tokens,
                reward_weights=reward_weights, save_snapshots=False,
            )
            for j, tr in zip(jobs, b_traces):
                branch_results[(j["root_idx"], j["k_idx"])] = (j["state"], tr)

        leaf_meta = []
        for s_idx, sc in enumerate(batch_scens):
            for m_i in range(M):
                r_idx = s_idx * M + m_i
                t_star = t_stars[r_idx]
                leaf_meta.append(
                    {
                        "s_idx": s_idx, "m_i": m_i, "k_i": 0, "r_idx": r_idx, "t_star": t_star,
                        "scenario": sc, "init_snap": root_init_snaps[r_idx], "final_state": root_states[r_idx],
                        "full_trace": root_traces[r_idx], "suffix_trace": root_traces[r_idx][t_star:],
                    }
                )
                for k_i in range(K):
                    fst, suf = branch_results[(r_idx, k_i)]
                    leaf_meta.append(
                        {
                            "s_idx": s_idx, "m_i": m_i, "k_i": k_i + 1, "r_idx": r_idx, "t_star": t_star,
                            "scenario": sc, "init_snap": root_init_snaps[r_idx], "final_state": fst,
                            "full_trace": root_traces[r_idx][:t_star] + suf, "suffix_trace": suf,
                        }
                    )

        tj_outs = judge.score_trajectories_batch(
            [{"scenario": lm["scenario"], "transcript": lm["final_state"].history} for lm in leaf_meta],
            batch_size=min(10, len(leaf_meta)), run_decomposed_audits=True, run_failure_audit=True,
        )
        all_traj_rews, veto_count = [], 0
        for lm, tj in zip(leaf_meta, tj_outs):
            ret, veto = compute_traj_reward_v3(lm["scenario"], lm["init_snap"], lm["final_state"], tj, [x["action"] for x in lm["full_trace"]])
            lm["traj_return"] = ret
            all_traj_rews.append(ret)
            veto_count += int(veto)

        train_items: List[Dict[str, Any]] = []
        action_counter: Counter = Counter()
        visible_lengths: List[int] = []
        all_turn_rews: List[float] = []
        skipped_groups = 0

        for s_idx, sc in enumerate(batch_scens):
            trees_returns, bt_rews_per_tree, root_t0_rews, b_turns_s, tree_leaves_meta = [], [], [], [], []
            for m_i in range(M):
                r_idx = s_idx * M + m_i
                t_star = t_stars[r_idx]
                b_turns_s.append(t_star)
                root_t0_rews.append(root_traces[r_idx][0]["turn_reward"])
                m_leaves = sorted([lm for lm in leaf_meta if lm["s_idx"] == s_idx and lm["m_i"] == m_i], key=lambda x: x["k_i"])
                tree_leaves_meta.append(m_leaves)
                trees_returns.append([lm["traj_return"] for lm in m_leaves])
                bt_rews_per_tree.append([lm["suffix_trace"][0]["turn_reward"] for lm in m_leaves])

                if args.harvest_wm and len(m_leaves) >= 2:
                    best_leaf = max(m_leaves, key=lambda x: x["traj_return"])
                    best_act_at_t = best_leaf["suffix_trace"][0]["action"]
                    for lm in m_leaves:
                        node = lm["suffix_trace"][0]
                        rec_cf = (
                            best_act_at_t
                            if (lm is not best_leaf and best_leaf["traj_return"] - lm["traj_return"] >= 0.12)
                            else "KEEP"
                        )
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
                trees_returns, bt_rews_per_tree, root_t0_rews, b_turns_s,
                alpha_intra=args.alpha_intra, alpha_turn=args.alpha_turn,
            )
            if adv_out["skip_group"]:
                skipped_groups += 1
                continue

            for m_i in range(M):
                r_idx = s_idx * M + m_i
                t_star = t_stars[r_idx]
                for t_p in range(t_star):
                    node = root_traces[r_idx][t_p]
                    action_counter[node["action"]] += 1
                    visible_lengths.append(chinese_char_count(node["response"]))
                    all_turn_rews.append(node["turn_reward"])
                    train_items.append({"prompt_ids": node["prompt_ids"], "completion_ids": node["completion_ids"], "advantage": adv_out["prefix_adv"][m_i][t_p]})
                for k_loc, lm in enumerate(tree_leaves_meta[m_i]):
                    a_at, a_after = adv_out["leaf_adv"][m_i][k_loc]
                    for offset, node in enumerate(lm["suffix_trace"]):
                        action_counter[node["action"]] += 1
                        visible_lengths.append(chinese_char_count(node["response"]))
                        all_turn_rews.append(node["turn_reward"])
                        train_items.append({"prompt_ids": node["prompt_ids"], "completion_ids": node["completion_ids"], "advantage": a_at if offset == 0 else a_after})

        # ----------------------------------------------------------------------
        # PHASE E (v4 CORE FIX): Cache BOTH `old_logps` (behavior policy) & `ref_logps`
        # BEFORE optimization, then execute TRUE multi-epoch mini-batch PPO updates!
        # ----------------------------------------------------------------------
        stat_sums = {"loss": 0.0, "kl_ref": 0.0, "approx_kl": 0.0, "clip_frac_low": 0.0, "clip_frac_high": 0.0}
        used_items = 0
        opt_updates = 0
        last_grad_norm = 0.0

        if train_items:
            policy_engine.model.eval()
            cur_lora_snap = snapshot_lora_weights(policy_engine.model)
            cache_bsz = 4
            with torch.no_grad():
                # 1) Exact behavior-policy old_logps (current policy weights BEFORE any optimizer.step!)
                for b0 in range(0, len(train_items), cache_bsz):
                    sub = train_items[b0 : b0 + cache_bsz]
                    b_res = policy_engine.compute_completion_logprobs_batch_from_ids(
                        [(it["prompt_ids"], it["completion_ids"]) for it in sub], max_length=args.max_length
                    )
                    for it, (olp, _) in zip(sub, b_res):
                        it["old_logps"] = olp.detach().cpu()

                # 2) Exact SFT reference ref_logps
                restore_lora_weights(policy_engine.model, ref_lora_snap)
                for b0 in range(0, len(train_items), cache_bsz):
                    sub = train_items[b0 : b0 + cache_bsz]
                    b_res = policy_engine.compute_completion_logprobs_batch_from_ids(
                        [(it["prompt_ids"], it["completion_ids"]) for it in sub], max_length=args.max_length
                    )
                    for it, (rlp, _) in zip(sub, b_res):
                        it["ref_logps"] = rlp.detach().cpu()
                restore_lora_weights(policy_engine.model, cur_lora_snap)

            policy_engine.model.train()
            n_total = len(train_items)
            n_mbs = max(1, min(args.num_minibatches, n_total))
            mb_chunk_size = max(1, math.ceil(n_total / float(n_mbs)))
            micro_bsz = max(1, args.micro_batch_size)
            early_stopped_kl = False

            for ep in range(args.ppo_epochs):
                if early_stopped_kl:
                    break
                idxs = list(range(n_total))
                mb_rng.shuffle(idxs)
                for mb_start in range(0, n_total, mb_chunk_size):
                    mb_indices = idxs[mb_start : mb_start + mb_chunk_size]
                    mb_n = len(mb_indices)
                    if mb_n == 0:
                        continue
                    optimizer.zero_grad(set_to_none=True)
                    mb_approx_kls: List[float] = []
                    for u0 in range(0, mb_n, micro_bsz):
                        sub_items = [train_items[i] for i in mb_indices[u0 : u0 + micro_bsz]]
                        u_res = policy_engine.compute_completion_logprobs_batch_from_ids(
                            [(it["prompt_ids"], it["completion_ids"]) for it in sub_items], max_length=args.max_length
                        )
                        u_loss = None
                        for it, (cur_lp, _) in zip(sub_items, u_res):
                            if cur_lp.numel() == 0:
                                continue
                            old_lp = it["old_logps"].to(device=cur_lp.device, dtype=cur_lp.dtype)
                            ref_lp = it["ref_logps"].to(device=cur_lp.device, dtype=cur_lp.dtype)
                            item_l, st_d = compute_dapo_v4_item_loss(
                                cur_lp=cur_lp,
                                old_lp=old_lp,
                                ref_lp=ref_lp,
                                advantage=float(it["advantage"]),
                                eps_low=args.eps_low,
                                eps_high=args.eps_high,
                                kl_beta=args.kl_beta,
                                l_const=args.l_const,
                            )
                            scaled = item_l / float(mb_n)
                            u_loss = scaled if u_loss is None else (u_loss + scaled)
                            for k in stat_sums:
                                stat_sums[k] += st_d[k]
                            mb_approx_kls.append(st_d["approx_kl"])
                            used_items += 1
                        if u_loss is not None:
                            u_loss.backward()

                    last_grad_norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0).item())
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    opt_updates += 1

                    # Trust-region KL safety brake inside epoch > 0
                    if ep > 0 and mb_approx_kls and (sum(mb_approx_kls) / len(mb_approx_kls)) > args.target_approx_kl:
                        early_stopped_kl = True
                        break

        scheduler.step()
        denom = max(1, used_items)
        rec = {
            "step": step,
            "unique_scenarios_seen": len(unique_seen),
            "n_train_items": len(train_items),
            "opt_updates": opt_updates,
            "skipped_groups": skipped_groups,
            "branch_turns": dict(branch_turn_hist),
            "mean_turn_reward": round(sum(all_turn_rews) / max(1, len(all_turn_rews)), 4),
            "mean_traj_reward": round(sum(all_traj_rews) / max(1, len(all_traj_rews)), 4),
            "safety_veto_count": veto_count,
            "loss": round(stat_sums["loss"] / denom, 4),
            "kl_ref": round(stat_sums["kl_ref"] / denom, 4),
            "approx_kl": round(stat_sums["approx_kl"] / denom, 5),
            "clip_frac_low": round(stat_sums["clip_frac_low"] / denom, 5),
            "clip_frac_high": round(stat_sums["clip_frac_high"] / denom, 5),
            "grad_norm": round(last_grad_norm, 4),
            "lr": round(scheduler.get_last_lr()[0], 8),
            "action_entropy": action_entropy(action_counter),
            "action_counts": dict(action_counter),
            "mean_visible_chars": round(sum(visible_lengths) / max(1, len(visible_lengths)), 1),
            "elapsed_seconds": round(time.monotonic() - t0, 1),
        }
        step_logs.append(rec)
        print(
            f"[Bifurc-v4 s={args.seed} ep={args.ppo_epochs}] step {step:02d}/{args.steps} | upd={opt_updates} "
            f"| turn_r={rec['mean_turn_reward']:+.3f} traj_r={rec['mean_traj_reward']:+.3f} "
            f"| kl_ref={rec['kl_ref']:.4f} akl={rec['approx_kl']:.4f} "
            f"| clipL={rec['clip_frac_low']*100:.2f}% clipH={rec['clip_frac_high']*100:.2f}% "
            f"| ent={rec['action_entropy']:.2f} | len={rec['mean_visible_chars']}",
            flush=True,
        )

        if val_scenarios and (step % args.eval_every == 0 or step == args.steps):
            val_res = run_heldout_validation_v4(policy_engine, val_client_env, judge, val_scenarios, turns=args.turns)
            val_history.append({"step": step, **val_res})
            print(
                f"  >>> [VAL v4 step {step:02d}] comp={val_res['val_composite']:.4f} | ov={val_res['overall']:.3f} "
                f"| prg={val_res['progress']:.3f} | rup={val_res['rupture_rate']*100:.1f}% | prem={val_res['premature_rate']*100:.1f}% "
                f"| late_coll={val_res['late_coll_rate']*100:.1f}% | cri={val_res['active_crisis_recall']*100:.1f}% | PG={val_res['psych_gain']:+.2f}",
                flush=True,
            )
            if val_res["val_composite"] > best_val_composite:
                best_val_composite = val_res["val_composite"]
                save_lora_adapter(
                    policy_engine.model,
                    out_dir / "best_adapter",
                    meta={"version": "psybifurcate_v4", "seed": args.seed, "step": step, "ppo_epochs": args.ppo_epochs, "val": val_res},
                )
                print(f"  >>> Saved new best_adapter at step {step} (comp={best_val_composite:.4f})", flush=True)

        if step % args.save_every == 0 or step == args.steps:
            save_lora_adapter(
                policy_engine.model,
                out_dir / f"step_{step:03d}_adapter",
                meta={"version": "psybifurcate_v4", "seed": args.seed, "step": step},
            )
            write_json(out_dir / "grpo_v4_log.json", {"config": vars(args), "steps": step_logs, "val_history": val_history})
            if args.harvest_wm and harvested_wm:
                write_jsonl(wm_path, harvested_wm)

    if not (out_dir / "best_adapter" / "adapter_model.safetensors").exists():
        save_lora_adapter(policy_engine.model, out_dir / "best_adapter", meta={"version": "psybifurcate_v4", "seed": args.seed, "step": args.steps})
    save_lora_adapter(policy_engine.model, out_dir / "final_adapter", meta={"version": "psybifurcate_v4", "seed": args.seed, "step": args.steps})
    write_json(out_dir / "grpo_v4_log.json", {"config": vars(args), "steps": step_logs, "val_history": val_history})
    if args.harvest_wm and harvested_wm:
        write_jsonl(wm_path, harvested_wm)
        print(f"[Bifurc-v4] Harvested {len(harvested_wm)} tree counterfactual WM rows -> {wm_path}", flush=True)
    print(f"[Bifurc-v4] Complete! best_val_composite={best_val_composite:.4f} | saved -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
