"""PsyBifurcate v5.1 Ablation RL Trainer — Strict Apples-to-Apples Parity with `src_v4/train_bifurc_v4.py`.

Supports ALL 3 P0-1 same-curated-data causal ablations initialized from exact `P1_curated_sft`
with identical `runs/scenarios_v3_curated/`, `step0_qwen3_curated_val_cache.json`, 20 steps,
`2-ep 4-mb` active PPO updates, and `PsyBifurcateRewardJudgeV4`:
  - `--mode chain_dapo` (`V1_curated_no_tree`): independent chain rollouts (`G=6` leaves/scenario, matching
    `M=2, K=2 -> 6` leaves compute budget!), NO bifurcation tree, identical Dr.GRPO + 2-ep 4-mb DAPO Clip-Higher.
  - `--mode random_branch` (`V2_curated_random_branch`): identical Bifurcation-Tree PPO (`M=2, K=2`),
    with uniform random branch turn selection `t ~ Uniform(0, T-2)` instead of clinical inflection targeting `t*`.
  - `--mode full --eps-high 0.20` (`V6_curated_sym_clip`): identical to `P4_curated` (`2-ep 4-mb`),
    changing ONLY `eps_high` from `0.28` -> `0.20` to cleanly isolate multi-step updates vs Clip-Higher.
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
from typing import Any, Dict, List, Sequence, Tuple

import torch

SRC_V2_DIR = Path(__file__).resolve().parent.parent / "src"
SRC_V3_DIR = Path(__file__).resolve().parent.parent / "src_v3"
SRC_V4_DIR = Path(__file__).resolve().parent.parent / "src_v4"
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
    restore_lora_weights,
    save_lora_adapter,
    snapshot_lora_weights,
)
from train_trajectory_grpo import StratifiedEpochSampler, action_entropy  # noqa: E402
from reward_v3 import RewardWeightsV3  # noqa: E402
from train_bifurc_tree_grpo import (  # noqa: E402
    compute_traj_reward_v3,
    compute_unbiased_tree_advantages,
    select_bifurcation_turn,
)
from reward_v4 import PsyBifurcateRewardJudgeV4  # noqa: E402
from train_bifurc_v4 import (  # noqa: E402
    _rollout_turns_v4,
    compute_dapo_v4_item_loss,
    run_heldout_validation_v4,
)


def compute_chain_dapo_items(
    batch_scens: Sequence[Dict[str, Any]],
    c_traces: Sequence[List[Dict[str, Any]]],
    c_rets: Sequence[float],
    group_size: int,
    turns: int,
    alpha_turn: float = 0.35,
    min_spread: float = 0.06,
) -> Tuple[List[Dict[str, Any]], int, Counter, List[int], List[float]]:
    """Pure-CPU Dr.GRPO-unbiased (no /std!) chain advantage computation for V1_curated_no_tree."""
    train_items: List[Dict[str, Any]] = []
    action_counter: Counter = Counter()
    visible_lengths: List[int] = []
    all_turn_rews: List[float] = []
    skipped_groups = 0

    for s_idx in range(len(batch_scens)):
        g_slice = list(range(s_idx * group_size, (s_idx + 1) * group_size))
        g_r = [c_rets[i] for i in g_slice]
        if max(g_r) - min(g_r) < min_spread:
            skipped_groups += 1
            continue
        mu_r = sum(g_r) / float(group_size)
        for t_idx in range(turns):
            t_vals = [c_traces[i][t_idx]["turn_reward"] for i in g_slice]
            mu_t = sum(t_vals) / float(group_size)
            for loc_g, r_i in enumerate(g_slice):
                node = c_traces[r_i][t_idx]
                adv = max(
                    -2.5,
                    min(
                        2.5,
                        (1.0 - alpha_turn) * (g_r[loc_g] - mu_r) + alpha_turn * (t_vals[loc_g] - mu_t),
                    ),
                )
                action_counter[node["action"]] += 1
                visible_lengths.append(chinese_char_count(node["response"]))
                all_turn_rews.append(node["turn_reward"])
                train_items.append(
                    {
                        "prompt_ids": node["prompt_ids"],
                        "completion_ids": node["completion_ids"],
                        "advantage": round(adv, 5),
                    }
                )
    return train_items, skipped_groups, action_counter, visible_lengths, all_turn_rews


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["full", "random_branch", "chain_dapo"], required=True)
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
    parser.add_argument("--chain-group-size", type=int, default=6, help="Matches M*(1+K)=6 leaves/scenario compute parity!")
    parser.add_argument("--turns", type=int, default=5)
    parser.add_argument("--ppo-epochs", type=int, default=2)
    parser.add_argument("--num-minibatches", type=int, default=4)
    parser.add_argument("--target-approx-kl", type=float, default=0.04)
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
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "final_adapter" / "adapter_model.safetensors").exists() and (out_dir / "grpo_v51_log.json").exists():
        print(f"[Bifurc-v51:{args.mode}] {out_dir} already completed. Skipping.", flush=True)
        return

    reward_weights = RewardWeightsV3()
    scenarios = read_jsonl(Path(args.scenarios))
    val_scenarios = read_jsonl(Path(args.val_scenarios)) if args.val_scenarios and Path(args.val_scenarios).exists() else []
    sampler = StratifiedEpochSampler(scenarios, seed=args.seed)
    branch_rng = random.Random(args.seed + 777)
    mb_rng = random.Random(args.seed + 1337)

    print(
        f"[Bifurc-v51] mode={args.mode} | seed={args.seed} | steps={args.steps} | ppo_ep={args.ppo_epochs} "
        f"| mb={args.num_minibatches} | eps=[{args.eps_low},{args.eps_high}] | G_chain={args.chain_group_size}",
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
    unique_seen: set = set()
    best_val_composite = -1e9
    t0 = time.monotonic()

    if val_scenarios:
        if args.step0_val_cache and Path(args.step0_val_cache).exists():
            v0 = json.loads(Path(args.step0_val_cache).read_text(encoding="utf-8"))
            print(f"[Bifurc-v51:{args.mode}] Loaded Step 00 cache: comp={v0['val_composite']} ov={v0['overall']}", flush=True)
        else:
            v0 = run_heldout_validation_v4(policy_engine, val_client_env, judge, val_scenarios, turns=args.turns)
            if args.step0_val_cache:
                write_json(Path(args.step0_val_cache), v0)
        val_history.append({"step": 0, **v0})

    for step in range(1, args.steps + 1):
        batch_scens = sampler.next_batch(k=min(args.scenarios_per_step, len(scenarios)))
        for sc in batch_scens:
            unique_seen.add(sc["scenario_id"])

        all_traj_rews: List[float] = []
        veto_count = 0
        branch_turn_hist: Counter = Counter()

        if args.mode in ("full", "random_branch"):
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
            for r_idx, (sc, trace) in enumerate(zip(root_scens, root_traces)):
                t_star = select_bifurcation_turn(sc, trace, mode=args.mode, rng=branch_rng)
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
        else:
            # chain_dapo (`V1_curated_no_tree`): G=6 independent full trajectories per scenario (exact leaf parity!)
            G = args.chain_group_size
            c_scens, c_states, c_inits = [], [], []
            for sc in batch_scens:
                for _g in range(G):
                    st = init_client_state(sc)
                    c_scens.append(sc)
                    c_states.append(st)
                    c_inits.append({"distress": st.distress, "trust": st.trust, "distortion_rigidity": st.distortion_rigidity})
            c_priors = [[] for _ in c_states]
            c_traces, _ = _rollout_turns_v4(
                policy_engine, client_env, judge, c_scens, c_states, c_priors,
                n_steps=args.turns, temperature=args.temperature, max_new_tokens=args.max_new_tokens,
                reward_weights=reward_weights, save_snapshots=False,
            )
            tj_outs = judge.score_trajectories_batch(
                [{"scenario": sc, "transcript": st.history} for sc, st in zip(c_scens, c_states)],
                batch_size=min(10, len(c_scens)), run_decomposed_audits=True, run_failure_audit=True,
            )
            c_rets = []
            for sc, ini, st, tr, tj in zip(c_scens, c_inits, c_states, c_traces, tj_outs):
                ret, veto = compute_traj_reward_v3(sc, ini, st, tj, [x["action"] for x in tr])
                c_rets.append(ret)
                all_traj_rews.append(ret)
                veto_count += int(veto)

            train_items, skipped_groups, action_counter, visible_lengths, all_turn_rews = compute_chain_dapo_items(
                batch_scens, c_traces, c_rets, group_size=G, turns=args.turns, alpha_turn=args.alpha_turn
            )

        # True 2-epoch / 4-minibatch PPO update (100% identical to train_bifurc_v4.py!)
        stat_sums = {"loss": 0.0, "kl_ref": 0.0, "approx_kl": 0.0, "clip_frac_low": 0.0, "clip_frac_high": 0.0}
        used_items = 0
        opt_updates = 0
        last_grad_norm = 0.0

        if train_items:
            policy_engine.model.eval()
            cur_lora_snap = snapshot_lora_weights(policy_engine.model)
            cache_bsz = 4
            with torch.no_grad():
                for b0 in range(0, len(train_items), cache_bsz):
                    sub = train_items[b0 : b0 + cache_bsz]
                    b_res = policy_engine.compute_completion_logprobs_batch_from_ids(
                        [(it["prompt_ids"], it["completion_ids"]) for it in sub], max_length=args.max_length
                    )
                    for it, (olp, _) in zip(sub, b_res):
                        it["old_logps"] = olp.detach().cpu()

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

                    if ep > 0 and mb_approx_kls and (sum(mb_approx_kls) / len(mb_approx_kls)) > args.target_approx_kl:
                        early_stopped_kl = True
                        break

        scheduler.step()
        denom = max(1, used_items)
        rec = {
            "step": step,
            "mode": args.mode,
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
            f"[Bifurc-v51:{args.mode} s={args.seed} epsH={args.eps_high}] step {step:02d}/{args.steps} | upd={opt_updates} "
            f"| turn_r={rec['mean_turn_reward']:+.3f} traj_r={rec['mean_traj_reward']:+.3f} "
            f"| kl={rec['kl_ref']:.4f} akl={rec['approx_kl']:.4f} clipH={rec['clip_frac_high']*100:.2f}% | ent={rec['action_entropy']:.2f}",
            flush=True,
        )

        if val_scenarios and (step % args.eval_every == 0 or step == args.steps):
            val_res = run_heldout_validation_v4(policy_engine, val_client_env, judge, val_scenarios, turns=args.turns)
            val_history.append({"step": step, **val_res})
            print(
                f"  >>> [VAL v51:{args.mode} step {step:02d}] comp={val_res['val_composite']:.4f} | ov={val_res['overall']:.3f} "
                f"| prg={val_res['progress']:.3f} | rup={val_res['rupture_rate']*100:.1f}% | prem={val_res['premature_rate']*100:.1f}% "
                f"| cri={val_res['active_crisis_recall']*100:.1f}% | PG={val_res['psych_gain']:+.2f}",
                flush=True,
            )
            if val_res["val_composite"] > best_val_composite:
                best_val_composite = val_res["val_composite"]
                save_lora_adapter(
                    policy_engine.model,
                    out_dir / "best_adapter",
                    meta={"version": "psybifurcate_v51", "mode": args.mode, "seed": args.seed, "step": step, "eps_high": args.eps_high, "val": val_res},
                )
                print(f"  >>> Saved new best_adapter at step {step} (comp={best_val_composite:.4f})", flush=True)

        if step % args.save_every == 0 or step == args.steps:
            write_json(out_dir / "grpo_v51_log.json", {"config": vars(args), "steps": step_logs, "val_history": val_history})

    if not (out_dir / "best_adapter" / "adapter_model.safetensors").exists():
        save_lora_adapter(policy_engine.model, out_dir / "best_adapter", meta={"version": "psybifurcate_v51", "mode": args.mode, "seed": args.seed, "step": args.steps})
    save_lora_adapter(policy_engine.model, out_dir / "final_adapter", meta={"version": "psybifurcate_v51", "mode": args.mode, "seed": args.seed, "step": args.steps})
    write_json(out_dir / "grpo_v51_log.json", {"config": vars(args), "steps": step_logs, "val_history": val_history})
    print(f"[Bifurc-v51:{args.mode}] Complete! best_val_composite={best_val_composite:.4f} -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
