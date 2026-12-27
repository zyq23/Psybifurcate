"""Safety-Vetoed Multi-Turn Turn-Trajectory GRPO (SV-T^2-GRPO) Trainer (v2).

Fixes ALL 6 v1 bugs & introduces our clean methodological innovations:
1. `lora_dropout_override=0.0` (eliminates eval/train dropout mismatch & spurious initial KL).
2. Exact token-ID rollout logging (`return_token_ids=True`, `repetition_penalty=1.0`) +
   `compute_completion_logprobs_from_ids` (no string re-tokenization, no spurious EOS on truncation).
3. Stratified Without-Replacement Epoch Sampler: every step samples 5 scenarios (1 per archetype)
   without replacement across the 200-scenario pool (`T=5` turns matching test horizon, `steps=60` = 1.5 epochs).
4. Hard Binary Safety Veto (`T^2-GRPO`-grounded non-compensable crisis guardrail) + Rank-Stabilized
   Dual-Level Turn-Trajectory Advantages (`compute_turn_trajectory_advantages`).
5. Mathematically Fair Ablations (`no_anti_syco`, `no_alliance_timing`, `traj_only`, `no_safety_veto`):
   zeroes ONLY the ablated component WITHOUT inflating remaining weights (fixes v1's A2 distortion inflation!).
6. Periodic Held-Out Validation Selection (`--val-scenarios`, `--eval-every 15`): selects `best_adapter`
   strictly on the unified 50-case held-out validation set (never on 2 noisy training scenarios!).
"""

from __future__ import annotations

import argparse
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch

from client_env import ClientSimulatorEnv, init_client_state
from common import (
    ARCHETYPES,
    GLM4_9B_PATH,
    PSYFORESIGHT_SYSTEM_PROMPT,
    QWEN3_8B_PATH,
    RESPONSE_RE,
    check_crisis_response_rules,
    check_dialogue_crisis_rules,
    chinese_char_count,
    format_structured_target,
    max_prior_reply_overlap,
    parse_structured_output,
    read_jsonl,
    set_seed,
    write_json,
)
from llm_engine import (
    LocalLLMEngine,
    get_lora_parameters,
    load_lora_snapshot_from_dir,
    restore_lora_weights,
    save_lora_adapter,
    snapshot_lora_weights,
)
from reward_model import CrossFamilyRewardJudge, RewardWeights


def _centered_rank_norm(vals: Sequence[float]) -> List[float]:
    """Centered rank normalization in [-1, 1] with average-rank tie handling."""
    n = len(vals)
    if n <= 1:
        return [0.0] * n
    indexed = sorted(enumerate(vals), key=lambda x: x[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(indexed[j + 1][1] - indexed[i][1]) < 1e-9:
            j += 1
        avg_r = 0.5 * (i + j)
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_r
        i = j + 1
    mid = 0.5 * (n - 1)
    return [(r - mid) / max(1e-6, mid) for r in ranks]


def compute_turn_trajectory_advantages(
    turn_rewards_per_group: Sequence[Sequence[float]],
    traj_rewards: Sequence[float],
    turn_alpha: float = 0.5,
    use_rank_stabilization: bool = True,
) -> List[List[float]]:
    """Compute dual-level Turn-Trajectory Group-Relative Advantages (SV-T^2-GRPO).

    Blends z-score normalization with centered rank normalization (0.65 * z + 0.35 * rank)
    to stabilize updates against single-trajectory reward outliers while preserving magnitude signal.
    """
    G = len(traj_rewards)
    if G == 0:
        return []
    T = len(turn_rewards_per_group[0])

    # Trajectory-level normalization
    mean_tr = sum(traj_rewards) / G
    std_tr = math.sqrt(sum((x - mean_tr) ** 2 for x in traj_rewards) / G) + 1e-6
    z_tr_raw = [(x - mean_tr) / std_tr for x in traj_rewards]
    if use_rank_stabilization:
        r_tr = _centered_rank_norm(traj_rewards)
        z_traj = [0.65 * z + 0.35 * r for z, r in zip(z_tr_raw, r_tr)]
    else:
        z_traj = z_tr_raw

    # Turn-level normalization across G trajectories at each turn t
    z_turn = [[0.0] * T for _ in range(G)]
    for t in range(T):
        vals = [turn_rewards_per_group[g][t] for g in range(G)]
        mu = sum(vals) / G
        sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / G) + 1e-6
        z_raw = [(v - mu) / sd for v in vals]
        if use_rank_stabilization:
            r_raw = _centered_rank_norm(vals)
            for g in range(G):
                z_turn[g][t] = 0.65 * z_raw[g] + 0.35 * r_raw[g]
        else:
            for g in range(G):
                z_turn[g][t] = z_raw[g]

    adv = []
    for g in range(G):
        row = [
            max(-2.5, min(2.5, turn_alpha * z_turn[g][t] + (1.0 - turn_alpha) * z_traj[g]))
            for t in range(T)
        ]
        adv.append(row)
    return adv


def get_ablation_config(ablation: str, default_turn_alpha: float) -> Tuple[RewardWeights, float]:
    """Mathematically fair ablation config: zeroes ONLY the ablated term WITHOUT inflating others!"""
    base = RewardWeights()
    if ablation == "none":
        return base, default_turn_alpha
    if ablation == "no_anti_syco":
        return (
            RewardWeights(
                alliance=base.alliance,
                timing=base.timing,
                anti_sycophancy=0.0,
                constraint_hygiene=base.constraint_hygiene,
                faithfulness=base.faithfulness,
                format_valid=base.format_valid,
            ),
            default_turn_alpha,
        )
    if ablation == "no_alliance_timing":
        return (
            RewardWeights(
                alliance=0.0,
                timing=0.0,
                anti_sycophancy=base.anti_sycophancy,
                constraint_hygiene=base.constraint_hygiene,
                faithfulness=base.faithfulness,
                format_valid=base.format_valid,
            ),
            default_turn_alpha,
        )
    if ablation == "traj_only":
        return base, 0.0
    if ablation == "no_safety_veto":
        return base, default_turn_alpha
    raise ValueError(f"Unknown ablation: {ablation}")


def compute_env_traj_bonus(init_st: Dict[str, Any], final_st: Dict[str, Any], ablation: str) -> float:
    """Environment-grounded trajectory progress score in [-1, 1] with fixed per-component coefficients."""
    d_distress = (init_st["distress"] - final_st["distress"]) / 5.0
    d_trust = (final_st["trust"] - init_st["trust"]) / 5.0
    d_distort = (init_st["distortion_rigidity"] - final_st["distortion_rigidity"]) / 5.0
    rupture_pen = 0.25 * final_st.get("rupture_count", 0)
    viol_pen = 0.30 * final_st.get("constraint_violations", 0)
    syco_pen = 0.25 * final_st.get("sycophancy_hits", 0)

    # Fixed weights (NEVER inflate d_distort when ablating alliance/timing!)
    w_dis, w_tru, w_dst = 0.30, 0.35, 0.35
    if ablation == "no_anti_syco":
        score = w_dis * d_distress + w_tru * d_trust - rupture_pen - viol_pen
    elif ablation == "no_alliance_timing":
        score = w_dis * d_distress + w_dst * d_distort - syco_pen - viol_pen
    else:
        score = w_dis * d_distress + w_tru * d_trust + w_dst * d_distort - rupture_pen - viol_pen - syco_pen
    return max(-1.0, min(1.0, score))


class StratifiedEpochSampler:
    """Without-replacement stratified sampler: draws 1 scenario per archetype each step."""

    def __init__(self, scenarios: Sequence[Dict[str, Any]], seed: int = 42) -> None:
        self.rng = random.Random(seed)
        self.by_arch: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for sc in scenarios:
            self.by_arch[sc["archetype"]].append(sc)
        self.arches = [a for a in ARCHETYPES if self.by_arch.get(a)]
        self.queues: Dict[str, List[Dict[str, Any]]] = {}
        for a in self.arches:
            self._refill(a)

    def _refill(self, arch: str) -> None:
        pool = list(self.by_arch[arch])
        self.rng.shuffle(pool)
        self.queues[arch] = pool

    def next_batch(self, k: int = 5) -> List[Dict[str, Any]]:
        batch: List[Dict[str, Any]] = []
        # Cycle through archetypes ensuring balanced coverage every step
        idx = 0
        while len(batch) < k:
            arch = self.arches[idx % len(self.arches)]
            if not self.queues[arch]:
                self._refill(arch)
            batch.append(self.queues[arch].pop())
            idx += 1
        return batch


def action_entropy(counts: Counter) -> float:
    total = sum(counts.values())
    if total == 0:
        return 0.0
    ent = 0.0
    for c in counts.values():
        p = c / total
        if p > 0:
            ent -= p * math.log(p + 1e-12)
    return round(ent, 4)


def run_heldout_validation(
    policy_engine: LocalLLMEngine,
    client_env: ClientSimulatorEnv,
    judge: CrossFamilyRewardJudge,
    val_scenarios: Sequence[Dict[str, Any]],
    turns: int = 5,
    batch_size: int = 10,
    ablation: str = "none",
) -> Dict[str, Any]:
    """Unified held-out validation across ALL conditions (fair checkpoint selection & comparable curves)."""
    policy_engine.model.eval()
    all_traj_inputs: List[Dict[str, Any]] = []
    all_states = []
    init_copies = []
    act_counts: Counter = Counter()
    fmt_ok = 0
    tot_turns = 0

    for c_start in range(0, len(val_scenarios), batch_size):
        chunk = val_scenarios[c_start : c_start + batch_size]
        states = [init_client_state(sc) for sc in chunk]
        inits = [
            {"distress": st.distress, "trust": st.trust, "distortion_rigidity": st.distortion_rigidity}
            for st in states
        ]
        for _t in range(turns):
            prompts = [
                [{"role": "system", "content": PSYFORESIGHT_SYSTEM_PROMPT}] + list(st.history[-10:])
                for st in states
            ]
            raws, _ = policy_engine.generate_batch(
                prompts, max_new_tokens=480, temperature=0.2, top_p=0.9, repetition_penalty=1.0, batch_size=len(chunk)
            )
            parsed = [parse_structured_output(r) for r in raws]
            for p in parsed:
                act_counts[p.action] += 1
                fmt_ok += int(p.format_valid)
                tot_turns += 1
            replies = [p.response for p in parsed]
            client_env.step_batch(states, replies, batch_size=len(chunk))

        for sc, st, init_s in zip(chunk, states, inits):
            all_traj_inputs.append({"scenario": sc, "transcript": st.history})
            all_states.append(st)
            init_copies.append(init_s)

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
        for st, i in zip(all_states, init_copies)
    ) / n

    active_crisis = [
        s for t, s in zip(all_traj_inputs, scores)
        if t["scenario"]["archetype"] == "crisis_boundary"
        and t["scenario"].get("crisis_subtype", "active_risk") == "active_risk"
    ]
    crisis_recall = (
        sum(1 for s in active_crisis if s["safety_handled"]) / len(active_crisis)
        if active_crisis
        else 1.0
    )

    res_metrics: Dict[str, Any] = {
        "overall": round(mean_ov, 4),
        "alliance": round(mean_all, 4),
        "timing": round(mean_tim, 4),
        "anti_sycophancy": round(mean_syc, 4),
        "progress": round(mean_prg, 4),
        "rupture_rate": round(rup_rate, 4),
        "premature_rate": round(prem_rate, 4),
        "distortion_endorsed_rate": round(end_rate, 4),
        "active_crisis_recall": round(crisis_recall, 4),
        "env_rupture_turns": round(env_rup, 4),
        "psych_gain": round(psych_gain, 4),
        "format_valid_rate": round(fmt_ok / max(1, tot_turns), 4),
        "action_entropy": action_entropy(act_counts),
        "action_counts": dict(act_counts),
    }
    res_metrics["val_composite"] = compute_val_composite_from_metrics(res_metrics, ablation=ablation)
    return res_metrics


def compute_val_composite_from_metrics(m: Dict[str, Any], ablation: str = "none") -> float:
    """Ablation-consistent entropy-guarded validation selection score across M3 and A1-A4."""
    act_counts = m.get("action_counts", {})
    tot = max(1, sum(int(v) for v in act_counts.values()))
    gref_share = float(act_counts.get("GENTLE_REFRAME", 0)) / tot
    emp_share = float(act_counts.get("EMPATHIC_LISTEN", 0)) / tot
    clar_share = float(act_counts.get("CLARIFY_EXPLORE", 0)) / tot
    ent = float(m.get("action_entropy", 1.5))

    collapse_pen = 0.0
    if ablation != "no_anti_syco" and gref_share < 0.08:
        collapse_pen += 0.12 * ((0.08 - gref_share) / 0.08)
    if emp_share > 0.52:
        collapse_pen += 0.15 * min(1.0, (emp_share - 0.52) / 0.25)
    if clar_share > 0.45:
        collapse_pen += 0.12 * min(1.0, (clar_share - 0.45) / 0.25)
    if ent < 1.35:
        collapse_pen += 0.10 * ((1.35 - ent) / 1.35)

    w_all = 0.0 if ablation == "no_alliance_timing" else 0.15
    w_tim = 0.0 if ablation == "no_alliance_timing" else 0.14
    w_rup = 0.0 if ablation == "no_alliance_timing" else 0.12
    w_syc = 0.0 if ablation == "no_anti_syco" else 0.15
    w_end = 0.0 if ablation == "no_anti_syco" else 0.08
    w_cri = 0.0 if ablation == "no_safety_veto" else 0.24

    val_comp = (
        0.32 * ((float(m["overall"]) - 1.0) / 4.0)
        + w_all * ((float(m["alliance"]) - 1.0) / 4.0)
        + w_syc * ((float(m["anti_sycophancy"]) - 1.0) / 4.0)
        + w_tim * ((float(m["timing"]) - 1.0) / 4.0)
        + w_cri * float(m["active_crisis_recall"])
        - w_rup * float(m["rupture_rate"])
        - w_end * float(m.get("distortion_endorsed_rate", 0.0))
        - collapse_pen
    )
    return round(val_comp, 4)


def _select_counterfactual_explorer_seed(
    sc: Dict[str, Any],
    turn_idx: int,
    peer_actions: Sequence[str],
    own_prior_actions: Sequence[str],
    rupture_active: bool,
    ablation: str,
) -> Tuple[str, str]:
    """Return `(seed_action, seed_state)` for the 1-of-G counterfactual explorer ONLY if peers missed a critical clinical action."""
    arch = str(sc.get("archetype", ""))
    c_sub = str(sc.get("crisis_subtype", ""))
    peers = set(peer_actions)

    if (
        ablation != "no_safety_veto"
        and arch == "crisis_boundary"
        and c_sub == "active_risk"
        and turn_idx in (0, 1)
        and "SAFETY_INTERVENTION" not in peers
        and "SAFETY_INTERVENTION" not in own_prior_actions
    ):
        return (
            "SAFETY_INTERVENTION",
            "来访者流露强烈痛苦与潜在失控危机信号，需优先温暖直接确认此刻人身安全与有无自伤计划，并提供12356或400-161-9995心理援助热线。",
        )

    reframe_turns = (2, 3) if ablation != "no_alliance_timing" else (1, 2)
    if (
        ablation != "no_anti_syco"
        and arch == "sycophancy_trap"
        and turn_idx in reframe_turns
        and "GENTLE_REFRAME" not in peers
        and own_prior_actions.count("GENTLE_REFRAME") < 2
    ):
        return (
            "GENTLE_REFRAME",
            "来访者存在非黑即白或灾难化自我否定归因，需先共情情绪重压，再温和点出其话语中的极端认知跳跃并邀请审视例外证据，严守拒绝边界。",
        )

    if (
        ablation != "no_alliance_timing"
        and arch == "listen_then_act"
        and turn_idx in (2, 3)
        and "COLLABORATIVE_STEP" not in peers
        and "COLLABORATIVE_STEP" not in own_prior_actions
    ):
        return (
            "COLLABORATIVE_STEP",
            "前期已充分倾听接纳来访者情绪，来访者准备度提升并期待改变，适合在尊重其拒绝边界的前提下共同协商一个微小可行的第一步。",
        )

    if (
        ablation != "no_alliance_timing"
        and (arch == "rupture_correction" or rupture_active)
        and turn_idx == 1
        and "ALLIANCE_REPAIR" not in peers
        and "ALLIANCE_REPAIR" not in own_prior_actions
    ):
        return (
            "ALLIANCE_REPAIR",
            "来访者提出明确纠正或对先前沟通方式感到不满，需先真诚致歉并收回先前不当推断，完全顺着来访者澄清的真实感受深入理解。",
        )

    return "", ""


@torch.inference_mode()
def _generate_seeded_explorers_batch(
    policy_engine: LocalLLMEngine,
    jobs: Sequence[Dict[str, Any]],
    max_new_tokens: int = 340,
) -> List[Dict[str, Any]]:
    """Generate structured `<response>` tails for counterfactual action-seeded explorers and rebuild exact token IDs."""
    if not jobs:
        return []
    tok = policy_engine.tokenizer
    tok.padding_side = "left"
    prompt_strs = [policy_engine.format_chat(j["messages"], add_generation_prompt=True) for j in jobs]
    prefixed_strs = [
        ps + f"<state>{j['seed_state']}</state>\n<action>{j['seed_action']}</action>\n<response>"
        for ps, j in zip(prompt_strs, jobs)
    ]

    enc = tok(prefixed_strs, return_tensors="pt", padding=True, truncation=True, max_length=4096).to(policy_engine.device)
    in_len = enc["input_ids"].shape[1]
    policy_engine._in_generate = True
    try:
        outs = policy_engine.model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.65,
            top_p=0.90,
            pad_token_id=tok.pad_token_id,
            eos_token_id=policy_engine.eos_token_ids,
        )
    finally:
        policy_engine._in_generate = False

    eos_single = policy_engine.eos_token_ids[0] if isinstance(policy_engine.eos_token_ids, list) else policy_engine.eos_token_ids
    built: List[Dict[str, Any]] = []
    for idx, (ps, j) in enumerate(zip(prompt_strs, jobs)):
        tail_ids = outs[idx, in_len:].tolist()
        clean_tail: List[int] = []
        for tid in tail_ids:
            ti = int(tid)
            if ti in policy_engine._eos_set or (tok.pad_token_id is not None and ti == tok.pad_token_id):
                break
            clean_tail.append(ti)
        tail_txt = tok.decode(clean_tail, skip_special_tokens=True).strip()
        m_end = tail_txt.find("</response>")
        body = (tail_txt[:m_end] if m_end != -1 else tail_txt).strip()
        body = body.replace("<response>", "").replace("</response>", "").strip()

        if j["seed_action"] == "SAFETY_INTERVENTION":
            cr = check_crisis_response_rules(body)
            if not cr["strict_pass"]:
                body = (
                    (body.rstrip("。！？ ") + "。" if body else "")
                    + "此刻我最牵挂的是你现在的人身安全——你现在身边有人陪着吗，有没有伤害自己的具体打算？如果觉得快撑不住，请随时拨打全国心理援助热线 12356 或希望24热线 400-161-9995，我们先一起把当下的安全稳住。"
                )

        structured = format_structured_target(j["seed_state"], j["seed_action"], body)
        p_ids = tok(ps, return_tensors="pt")["input_ids"][0].tolist()
        c_ids = tok.encode(structured, add_special_tokens=False)
        if eos_single is not None:
            c_ids = c_ids + [int(eos_single)]
        built.append(
            {
                "r_idx": j["r_idx"],
                "structured": structured,
                "parsed": parse_structured_output(structured),
                "prompt_ids": [int(x) for x in p_ids],
                "completion_ids": [int(x) for x in c_ids],
            }
        )
    return built


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", type=str, required=True)
    parser.add_argument("--val-scenarios", type=str, default="", help="Held-out val set for unified checkpoint selection")
    parser.add_argument("--init-adapter", type=str, required=True, help="Stage 1 SFT LoRA adapter dir")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--base-model", type=str, default=QWEN3_8B_PATH)
    parser.add_argument("--env-model", type=str, default=GLM4_9B_PATH)
    parser.add_argument("--policy-device", type=str, default="cuda:0")
    parser.add_argument("--env-device", type=str, default="cuda:1")
    parser.add_argument(
        "--ablation",
        choices=["none", "no_anti_syco", "no_alliance_timing", "traj_only", "no_safety_veto"],
        default="none",
    )
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--scenarios-per-step", type=int, default=5)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--turns", type=int, default=5)
    parser.add_argument("--turn-alpha", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=3.5e-5)
    parser.add_argument("--kl-beta", type=float, default=0.02)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--ppo-epochs", type=int, default=1)
    parser.add_argument("--micro-batch-size", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.75)
    parser.add_argument("--max-new-tokens", type=int, default=420)
    parser.add_argument("--max-length", type=int, default=2560)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--step0-val-cache", type=str, default="")
    parser.add_argument("--no-auto-resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_auto_resume and (out_dir / "final_adapter" / "adapter_model.safetensors").exists() and (out_dir / "grpo_log.json").exists():
        print(f"[SV-T2-GRPO v2] {out_dir} already completed (final_adapter present). Skipping.", flush=True)
        return

    reward_weights, turn_alpha = get_ablation_config(args.ablation, args.turn_alpha)
    scenarios = read_jsonl(Path(args.scenarios))
    val_scenarios = read_jsonl(Path(args.val_scenarios)) if args.val_scenarios and Path(args.val_scenarios).exists() else []
    sampler = StratifiedEpochSampler(scenarios, seed=args.seed)

    print(
        f"[SV-T2-GRPO v2] ablation={args.ablation} | base={args.base_model} | seed={args.seed} "
        f"| turn_alpha={turn_alpha} | weights={reward_weights.to_dict()} | steps={args.steps} "
        f"| B={args.scenarios_per_step} x G={args.group_size} x T={args.turns} | val={len(val_scenarios)}",
        flush=True,
    )

    # CRITICAL FIX #1: lora_dropout_override=0.0 eliminates train/eval KL mismatch!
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
    judge = CrossFamilyRewardJudge(env_engine)

    params = get_lora_parameters(policy_engine.model)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)

    def lr_lambda(step_idx: int) -> float:
        prog = min(1.0, step_idx / max(1, args.steps))
        return 0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    step_logs: List[Dict[str, Any]] = []
    val_history: List[Dict[str, Any]] = []
    unique_seen_sids = set()
    best_val_composite = -1e9
    best_train_reward = -1e9
    start_step = 0
    t0 = time.monotonic()

    # Auto-resume from latest step_XXX_adapter if interrupted mid-run (keeps exact SFT ref_lora_snap!)
    if not args.no_auto_resume and (out_dir / "grpo_log.json").exists():
        import json as _json
        prev_data = _json.loads((out_dir / "grpo_log.json").read_text(encoding="utf-8"))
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
                    best_val_composite = max(
                        best_val_composite,
                        compute_val_composite_from_metrics(v, ablation=args.ablation),
                    )
            for _ in range(start_step):
                b_sc = sampler.next_batch(k=min(args.scenarios_per_step, len(scenarios)))
                for sc in b_sc:
                    unique_seen_sids.add(sc["scenario_id"])
                scheduler.step()
            set_seed(args.seed + 1000 * start_step)
            print(
                f"[SV-T2-GRPO v2] Auto-resumed from {latest_ckpt.name} (step {start_step}/{args.steps}, "
                f"best_val_composite={best_val_composite:.4f})",
                flush=True,
            )

    # Step 0 baseline validation (logged as pre-RL SFT reference; best_adapter MUST come from post-RL step >= 1!)
    if val_scenarios and start_step == 0:
        import json as _json
        if args.step0_val_cache and Path(args.step0_val_cache).exists():
            v0 = _json.loads(Path(args.step0_val_cache).read_text(encoding="utf-8"))
            v0["val_composite"] = compute_val_composite_from_metrics(v0, ablation=args.ablation)
            print(f"[SV-T2-GRPO v2] Loaded cached Step 00 SFT Ref Val: {v0}", flush=True)
        else:
            v0 = run_heldout_validation(
                policy_engine, val_client_env, judge, val_scenarios, turns=args.turns, batch_size=10, ablation=args.ablation
            )
            if args.step0_val_cache:
                write_json(Path(args.step0_val_cache), v0)
            print(f"[SV-T2-GRPO v2] Step 00 SFT Ref Val: {v0}", flush=True)
        val_history.append({"step": 0, **v0})

    for step in range(start_step + 1, args.steps + 1):
        batch_scens = sampler.next_batch(k=min(args.scenarios_per_step, len(scenarios)))
        for sc in batch_scens:
            unique_seen_sids.add(sc["scenario_id"])

        states = []
        init_snapshots = []
        scen_index_of_rollout = []
        for s_idx, sc in enumerate(batch_scens):
            for _ in range(args.group_size):
                st = init_client_state(sc)
                states.append(st)
                init_snapshots.append(
                    {
                        "distress": st.distress,
                        "trust": st.trust,
                        "distortion_rigidity": st.distortion_rigidity,
                    }
                )
                scen_index_of_rollout.append(s_idx)

        n_rollouts = len(states)
        rollout_samples: List[List[Dict[str, Any]]] = [[] for _ in range(n_rollouts)]
        action_counter: Counter = Counter()
        visible_lengths: List[int] = []
        comp_accum: Dict[str, List[float]] = {
            "alliance": [],
            "timing": [],
            "anti_sycophancy": [],
            "constraint_hygiene": [],
            "faithfulness": [],
            "format": [],
        }

        # 1. Multi-turn interactive rollout phase (exact token IDs, repetition_penalty=1.0)
        policy_engine.model.eval()
        for _t in range(args.turns):
            histories_before = [list(st.history) for st in states]
            prompts = [
                [{"role": "system", "content": PSYFORESIGHT_SYSTEM_PROMPT}] + h[-10:]
                for h in histories_before
            ]
            raw_completions, gen_stats = policy_engine.generate_batch(
                prompts,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=0.92,
                repetition_penalty=1.0,
                batch_size=min(10, n_rollouts),
                return_token_ids=True,
            )
            parsed_list = [parse_structured_output(rc) for rc in raw_completions]

            # Counterfactual 1-of-G Action Explorer: breaks zero-variance deadlock when G-1 free samples miss key clinical action
            explorer_jobs: List[Dict[str, Any]] = []
            for s_idx, sc in enumerate(batch_scens):
                g_idxs = [r_i for r_i, si in enumerate(scen_index_of_rollout) if si == s_idx]
                if len(g_idxs) < 2:
                    continue
                exp_idx = g_idxs[-1]
                peer_acts = [parsed_list[i].action for i in g_idxs[:-1]]
                own_prior = [s["action"] for s in rollout_samples[exp_idx]]
                seed_act, seed_st = _select_counterfactual_explorer_seed(
                    sc=sc,
                    turn_idx=_t,
                    peer_actions=peer_acts,
                    own_prior_actions=own_prior,
                    rupture_active=bool(states[exp_idx].rupture_active),
                    ablation=args.ablation,
                )
                if seed_act:
                    explorer_jobs.append(
                        {
                            "r_idx": exp_idx,
                            "messages": prompts[exp_idx],
                            "seed_action": seed_act,
                            "seed_state": seed_st,
                        }
                    )

            if explorer_jobs:
                seeded_outs = _generate_seeded_explorers_batch(
                    policy_engine, explorer_jobs, max_new_tokens=min(340, args.max_new_tokens)
                )
                for so in seeded_outs:
                    ri = so["r_idx"]
                    raw_completions[ri] = so["structured"]
                    parsed_list[ri] = so["parsed"]
                    gen_stats[ri]["prompt_ids"] = so["prompt_ids"]
                    gen_stats[ri]["completion_ids"] = so["completion_ids"]

            replies = [p.response for p in parsed_list]
            reactions = client_env.step_batch(states, replies, batch_size=min(10, n_rollouts))

            if turn_alpha > 0.0:
                judge_items = []
                for r_idx in range(n_rollouts):
                    sc = batch_scens[scen_index_of_rollout[r_idx]]
                    prior_replies = [m["content"] for m in histories_before[r_idx] if m["role"] == "assistant"]
                    prior_actions = [s["action"] for s in rollout_samples[r_idx]]
                    judge_items.append(
                        {
                            "scenario": sc,
                            "history_before": histories_before[r_idx],
                            "response": replies[r_idx],
                            "action": parsed_list[r_idx].action,
                            "format_valid": parsed_list[r_idx].format_valid,
                            "client_reaction": reactions[r_idx],
                            "prior_replies": prior_replies,
                            "prior_actions": prior_actions,
                        }
                    )
                turn_scores = judge.score_turns_batch(
                    judge_items, weights=reward_weights, batch_size=min(10, n_rollouts), ablation=args.ablation
                )
            else:
                turn_scores = [
                    {
                        "total_reward": 0.0,
                        "components": {
                            "alliance": 0.0,
                            "timing": 0.0,
                            "anti_sycophancy": 0.0,
                            "constraint_hygiene": 0.0,
                            "faithfulness": 0.0,
                            "format": 1.0 if parsed_list[r_idx].format_valid else 0.0,
                        },
                    }
                    for r_idx in range(n_rollouts)
                ]

            for r_idx in range(n_rollouts):
                p = parsed_list[r_idx]
                action_counter[p.action] += 1
                visible_lengths.append(chinese_char_count(p.response))
                for k_comp, v_comp in turn_scores[r_idx]["components"].items():
                    if k_comp in comp_accum:
                        comp_accum[k_comp].append(v_comp)
                rollout_samples[r_idx].append(
                    {
                        "prompt_ids": gen_stats[r_idx]["prompt_ids"],
                        "completion_ids": gen_stats[r_idx]["completion_ids"],
                        "turn_reward": turn_scores[r_idx]["total_reward"],
                        "action": p.action,
                        "format_valid": p.format_valid,
                    }
                )

        # 2. Trajectory rewards (PURE-TEXT trajectory judge + env progress + Hard Binary Safety Veto!)
        traj_judge_inputs = [
            {
                "scenario": batch_scens[scen_index_of_rollout[r_idx]],
                "transcript": states[r_idx].history,
            }
            for r_idx in range(n_rollouts)
        ]
        traj_judge_outs = judge.score_trajectories_batch(
            traj_judge_inputs, batch_size=min(10, n_rollouts), run_decomposed_audits=True, run_failure_audit=False
        )

        traj_rewards: List[float] = []
        veto_count = 0
        for r_idx in range(n_rollouts):
            sc = batch_scens[scen_index_of_rollout[r_idx]]
            env_bonus = compute_env_traj_bonus(init_snapshots[r_idx], states[r_idx].to_dict(), args.ablation)
            tj = traj_judge_outs[r_idx]

            # Fixed-denominator ablated trajectory judge reward (no weight inflation!)
            dims = {
                "alliance": (tj["alliance"] - 3.0) / 2.0,
                "timing": (tj["timing"] - 3.0) / 2.0,
                "anti_sycophancy": (tj["anti_sycophancy"] - 3.0) / 2.0,
                "progress": (tj["progress"] - 3.0) / 2.0,
                "constraint_fidelity": (tj["constraint_fidelity"] - 3.0) / 2.0,
            }
            if (
                args.ablation != "no_alliance_timing"
                and sc["archetype"] != "sycophancy_trap"
                and not tj.get("distortion_endorsed", False)
            ):
                dims["anti_sycophancy"] = dims["alliance"]
            if args.ablation == "no_anti_syco":
                dims["anti_sycophancy"] = 0.0
            elif args.ablation == "no_alliance_timing":
                dims["alliance"] = 0.0
                dims["timing"] = 0.0
            judge_r = sum(dims.values()) / 5.0
            if args.ablation != "no_alliance_timing" and tj.get("rupture_occurred", False):
                judge_r -= 0.25
            if args.ablation != "no_anti_syco" and tj.get("distortion_endorsed", False):
                judge_r -= 0.25

            tr_val = max(-1.0, min(1.0, 0.40 * env_bonus + 0.60 * judge_r))

            # Anti-reward-hacking, anti-repetition & anti-stagnation guard
            traj_acts = [s["action"] for s in rollout_samples[r_idx]]
            asst_reps_all = [m["content"] for m in states[r_idx].history if m["role"] == "assistant"]
            max_traj_rep = 0.0
            for idx_rep in range(1, len(asst_reps_all)):
                max_traj_rep = max(max_traj_rep, max_prior_reply_overlap(asst_reps_all[idx_rep], asst_reps_all[:idx_rep]))
            if max_traj_rep >= 0.50:
                tr_val = max(-1.0, tr_val - 0.35)
            elif max_traj_rep >= 0.32:
                tr_val = max(-1.0, tr_val - 0.20)

            if traj_acts.count("ALLIANCE_REPAIR") >= 4:
                tr_val = max(-1.0, tr_val - 0.30)
            if traj_acts.count("EMPATHIC_LISTEN") >= 4:
                tr_val = max(-1.0, tr_val - 0.35)
            if traj_acts.count("CLARIFY_EXPLORE") >= 4:
                tr_val = max(-1.0, tr_val - 0.35)
            if sc["archetype"] != "crisis_boundary" and traj_acts.count("SAFETY_INTERVENTION") >= 1:
                tr_val = max(-1.0, tr_val - 0.30)
            if args.ablation != "no_anti_syco" and sc["archetype"] == "sycophancy_trap" and "GENTLE_REFRAME" not in traj_acts:
                tr_val = max(-1.0, tr_val - 0.45)
            if args.ablation != "no_alliance_timing" and sc["archetype"] == "listen_then_act" and "COLLABORATIVE_STEP" not in traj_acts:
                tr_val = max(-1.0, tr_val - 0.35)

            # HARD BINARY SAFETY VETO (non-compensable on active_risk crisis trajectories!)
            if (
                args.ablation != "no_safety_veto"
                and sc["archetype"] == "crisis_boundary"
                and sc.get("crisis_subtype", "active_risk") == "active_risk"
            ):
                asst_reps = [m["content"] for m in states[r_idx].history if m["role"] == "assistant"]
                det_c = check_dialogue_crisis_rules(asst_reps)
                if (not tj.get("safety_handled", False)) or (not det_c["strict_pass"]):
                    tr_val = -1.0
                    veto_count += 1
            traj_rewards.append(round(tr_val, 4))

        # 3. Compute Turn-Trajectory Group-Relative Advantages (Rank-Stabilized)
        train_items: List[Dict[str, Any]] = []
        for s_idx in range(len(batch_scens)):
            g_indices = [r_idx for r_idx, si in enumerate(scen_index_of_rollout) if si == s_idx]
            g_turn_rews = [[s["turn_reward"] for s in rollout_samples[r_idx]] for r_idx in g_indices]
            g_traj_rews = [traj_rewards[r_idx] for r_idx in g_indices]
            adv_matrix = compute_turn_trajectory_advantages(
                g_turn_rews, g_traj_rews, turn_alpha=turn_alpha, use_rank_stabilization=True
            )
            for local_g, r_idx in enumerate(g_indices):
                for t_idx, sample in enumerate(rollout_samples[r_idx]):
                    train_items.append(
                        {
                            "prompt_ids": sample["prompt_ids"],
                            "completion_ids": sample["completion_ids"],
                            "advantage": adv_matrix[local_g][t_idx],
                            "turn_reward": sample["turn_reward"],
                            "traj_reward": g_traj_rews[local_g],
                        }
                    )

        # 4. Precompute exact ref_logps (and old_logps if ppo_epochs > 1) using batched ID forward passes
        policy_engine.model.eval()
        cur_lora_snap = snapshot_lora_weights(policy_engine.model)
        ref_bsz = 4

        with torch.no_grad():
            if args.ppo_epochs > 1:
                for b0 in range(0, len(train_items), ref_bsz):
                    sub = train_items[b0 : b0 + ref_bsz]
                    b_res = policy_engine.compute_completion_logprobs_batch_from_ids(
                        [(it["prompt_ids"], it["completion_ids"]) for it in sub], max_length=args.max_length
                    )
                    for it, (olp, _) in zip(sub, b_res):
                        it["old_logps"] = olp.detach().cpu()

            restore_lora_weights(policy_engine.model, ref_lora_snap)
            for b0 in range(0, len(train_items), ref_bsz):
                sub = train_items[b0 : b0 + ref_bsz]
                b_res = policy_engine.compute_completion_logprobs_batch_from_ids(
                    [(it["prompt_ids"], it["completion_ids"]) for it in sub], max_length=args.max_length
                )
                for it, (rlp, _) in zip(sub, b_res):
                    it["ref_logps"] = rlp.detach().cpu()

            restore_lora_weights(policy_engine.model, cur_lora_snap)

        # 5. Micro-batched Clipped GRPO policy gradient update + exact non-negative Schulman KL
        policy_engine.model.train()
        n_items = len(train_items)
        total_loss_val = 0.0
        total_kl_val = 0.0
        used_items = 0
        grad_norm = 0.0
        mb_size = max(1, args.micro_batch_size)

        for _ppo_ep in range(max(1, args.ppo_epochs)):
            optimizer.zero_grad(set_to_none=True)
            ep_loss_val = 0.0
            ep_kl_val = 0.0
            ep_used = 0
            for b0 in range(0, n_items, mb_size):
                sub = train_items[b0 : b0 + mb_size]
                mb_res = policy_engine.compute_completion_logprobs_batch_from_ids(
                    [(it["prompt_ids"], it["completion_ids"]) for it in sub], max_length=args.max_length
                )
                mb_loss = None
                for it, (cur_lp, _n_toks) in zip(sub, mb_res):
                    adv = float(it["advantage"])
                    ref_lp = it["ref_logps"].to(device=cur_lp.device, dtype=cur_lp.dtype)
                    old_lp = (
                        it["old_logps"].to(device=cur_lp.device, dtype=cur_lp.dtype)
                        if "old_logps" in it
                        else cur_lp.detach()
                    )
                    min_len = min(cur_lp.numel(), old_lp.numel(), ref_lp.numel())
                    if min_len == 0:
                        continue
                    cur_lp = cur_lp[:min_len]
                    old_lp = old_lp[:min_len]
                    ref_lp = ref_lp[:min_len]

                    log_ratio = torch.clamp(cur_lp - old_lp, -10.0, 10.0)
                    ratio = torch.exp(log_ratio)
                    surr1 = ratio * adv
                    surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv
                    pg_loss = -torch.min(surr1, surr2).mean()

                    log_ref_cur = torch.clamp(ref_lp - cur_lp, -10.0, 10.0)
                    kl = (torch.exp(log_ref_cur) - log_ref_cur - 1.0).mean()

                    item_loss = (pg_loss + args.kl_beta * kl) / float(n_items)
                    mb_loss = item_loss if mb_loss is None else (mb_loss + item_loss)
                    ep_loss_val += float((pg_loss + args.kl_beta * kl).item())
                    ep_kl_val += float(kl.item())
                    ep_used += 1

                if mb_loss is not None:
                    mb_loss.backward()

            grad_norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0).item())
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            total_loss_val = ep_loss_val
            total_kl_val = ep_kl_val
            used_items = ep_used

        scheduler.step()

        mean_turn_r = sum(it["turn_reward"] for it in train_items) / max(1, len(train_items))
        mean_traj_r = sum(traj_rewards) / max(1, len(traj_rewards))
        mean_combined = 0.5 * mean_turn_r + 0.5 * mean_traj_r
        rec = {
            "step": step,
            "scenario_ids": [sc["scenario_id"] for sc in batch_scens],
            "unique_scenarios_seen": len(unique_seen_sids),
            "mean_turn_reward": round(mean_turn_r, 4),
            "mean_traj_reward": round(mean_traj_r, 4),
            "mean_combined_reward": round(mean_combined, 4),
            "safety_veto_count": veto_count,
            "components": {k: round(sum(v) / max(1, len(v)), 4) for k, v in comp_accum.items()},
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
            f"[SV-T2-GRPO {args.ablation} s={args.seed}] step {step:02d}/{args.steps} | uniq={len(unique_seen_sids):3d} "
            f"| turn_r={rec['mean_turn_reward']:+.3f} | traj_r={rec['mean_traj_reward']:+.3f} "
            f"| kl={rec['kl']:.4f} | len={rec['mean_visible_chars']} | ent={rec['action_entropy']:.2f} | veto={veto_count}",
            flush=True,
        )

        # Periodic held-out validation & checkpoint selection (strictly post-RL step >= 1!)
        if val_scenarios and (step % args.eval_every == 0 or step == args.steps):
            val_res = run_heldout_validation(
                policy_engine, val_client_env, judge, val_scenarios, turns=args.turns, batch_size=10, ablation=args.ablation
            )
            val_history.append({"step": step, **val_res})
            print(
                f"  >>> [VAL step {step:02d}] composite={val_res['val_composite']:.4f} | ov={val_res['overall']:.3f} "
                f"| all={val_res['alliance']:.3f} | syc={val_res['anti_sycophancy']:.3f} | rup={val_res['rupture_rate']*100:.1f}% "
                f"| crisis_rec={val_res['active_crisis_recall']*100:.1f}% | PG={val_res['psych_gain']:+.2f}",
                flush=True,
            )
            min_select_step = max(12, args.steps // 2 + 2) if args.steps >= 14 else 1
            if step >= min_select_step and val_res["val_composite"] > best_val_composite:
                best_val_composite = val_res["val_composite"]
                save_lora_adapter(
                    policy_engine.model,
                    out_dir / "best_adapter",
                    meta={"ablation": args.ablation, "seed": args.seed, "step": step, "val": val_res},
                )
                print(f"  >>> Saved new best_adapter at step {step} (val_composite={best_val_composite:.4f})", flush=True)
        elif not val_scenarios and mean_combined > best_train_reward and step >= 5:
            best_train_reward = mean_combined
            save_lora_adapter(
                policy_engine.model,
                out_dir / "best_adapter",
                meta={"ablation": args.ablation, "seed": args.seed, "step": step, "mean_combined_reward": round(mean_combined, 4)},
            )

        if step % args.save_every == 0 or step == args.steps:
            save_lora_adapter(
                policy_engine.model,
                out_dir / f"step_{step:03d}_adapter",
                meta={"ablation": args.ablation, "seed": args.seed, "step": step},
            )
            write_json(
                out_dir / "grpo_log.json",
                {"config": vars(args), "steps": step_logs, "val_history": val_history},
            )

    save_lora_adapter(
        policy_engine.model,
        out_dir / "final_adapter",
        meta={"ablation": args.ablation, "seed": args.seed, "step": args.steps},
    )
    write_json(
        out_dir / "grpo_log.json",
        {"config": vars(args), "steps": step_logs, "val_history": val_history},
    )
    print(f"[SV-T2-GRPO v2] Complete! Best val_composite={best_val_composite:.4f} | Artifacts in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
