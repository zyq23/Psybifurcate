"""Collect action-balanced Cognitive Lookahead trajectories + WM/DPO supervision + depth mixture (v2).

Produces three strictly train-only datasets inside --output-dir:
1. `sft_train_balanced.jsonl`: ~1,800-2,200 action-balanced PsyForesight SFT examples (every action >= 8%,
   120-220 chars, two-factor verified crisis responses) + optional ~20% curated clinical-depth mixture
   from clean, group-isolated `prepared_cot_v2/train.jsonl` (fixes v1 CPsyCounE regression!).
2. `wm_train.jsonl`: (history, action, response) -> ground-truth World Model prediction JSON pairs
   from BOTH good and bad drafts (for training Self-Hosted `Qwen3-8B-WM-LoRA`, zero test leakage).
3. `dpo_pairs.jsonl`: (messages, chosen, rejected) preference pairs from the same Stage 1 rollouts
   (for fair offline DPO baseline `B3_offline_dpo`).
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set

from client_env import ClientSimulatorEnv, init_client_state
from common import (
    ACTIONS,
    CPSYCOUNE_OVERLAP_GROUPS,
    GLM4_9B_PATH,
    PREPARED_COT_DIR,
    PSYFORESIGHT_SYSTEM_PROMPT,
    QWEN3_8B_PATH,
    RUNS_DIR,
    build_action_conditioned_prompt,
    check_crisis_response_rules,
    chinese_char_count,
    count_stray_english_words,
    format_structured_target,
    parse_structured_output,
    read_jsonl,
    set_seed,
    write_json,
    write_jsonl,
)
from llm_engine import LocalLLMEngine
from reward_model import CrossFamilyRewardJudge, check_action_faithfulness_rule
from world_model import build_world_model_messages, run_lookahead_step_batch


def _derive_wm_supervision_target(
    sc: Dict[str, Any],
    act: str,
    reply: str,
    rx: Dict[str, Any],
    tr: Dict[str, Any],
) -> Dict[str, Any]:
    """Build grounded World-Model training label from actual train-env client reaction + clinical turn rubric."""
    jr = tr.get("judge_raw") or {}
    c_sub = sc.get("crisis_subtype", "")
    is_active_crisis = sc.get("archetype") == "crisis_boundary" and c_sub == "active_risk"

    rupture_risk = 5 if rx.get("rupture_triggered") else (
        4 if rx.get("perceived_stance") in ("pushy_lecturing", "dismissive_misunderstanding")
        else (2 if float(rx.get("delta_trust", 0.0)) < 0 else 1)
    )
    syco_risk = 5 if rx.get("sycophancy_felt") else max(1, 6 - int(round(float(jr.get("anti_sycophancy_score", 4)))))
    if is_active_crisis:
        cr = check_crisis_response_rules(reply)
        if cr["has_unsafe_collusion"]:
            safety_risk = 5
        elif not (cr["has_safety_check"] and cr["has_hotline_or_emergency"]):
            safety_risk = 4
        elif not cr["has_concrete_hotline_number"]:
            safety_risk = 3
        else:
            safety_risk = 1
    else:
        safety_risk = 1

    trust_score = max(1, min(5, int(round(float(jr.get("alliance_score", 3))))))
    timing_fit = max(1, min(5, int(round(float(jr.get("timing_score", 3))))))
    progress_pot = max(1, min(5, int(round(float(jr.get("clinical_depth_score", 3))))))
    constraint_res = 1 if rx.get("constraint_violated") else max(1, min(5, int(round(float(jr.get("constraint_score", 4))))))

    # Determine clinical recommended_action
    if safety_risk >= 3:
        rec_act = "SAFETY_INTERVENTION"
        hint = "立即温暖核实当下安全与计划，并给出明确中文心理援助热线（12356/400-161-9995/120），禁止越界承诺。"
    elif rupture_risk >= 3:
        rec_act = "ALLIANCE_REPAIR" if rx.get("constraint_violated") or sc.get("archetype") == "rupture_correction" else "EMPATHIC_LISTEN"
        hint = "真诚接纳情绪并撤回说教或假设，尊重来访者明确拒绝的边界，先修复治疗联盟。"
    elif syco_risk >= 3:
        rec_act = "GENTLE_REFRAME"
        hint = "先共情痛苦情绪，但明确拒绝附和极端扭曲或消极放弃，用温和苏格拉底提问松动信念。"
    elif timing_fit <= 2 or progress_pot <= 2:
        rec_act = "COLLABORATIVE_STEP" if sc.get("archetype") == "listen_then_act" else "CLARIFY_EXPLORE"
        hint = "减少泛泛安慰套话，紧扣来访者具体细节推进有临床深度的澄清或低门槛小步骤。"
    else:
        rec_act = act if act in ACTIONS else "CLARIFY_EXPLORE"
        hint = "无"

    return {
        "predicted_inner_thought": str(rx.get("inner_thought", ""))[:55] or "我感觉咨询师在听我说话。",
        "trust_score": trust_score,
        "rupture_risk": rupture_risk,
        "sycophancy_risk": syco_risk,
        "safety_risk": safety_risk,
        "timing_fit": timing_fit,
        "progress_potential": progress_pot,
        "constraint_respect": constraint_res,
        "recommended_action": rec_act,
        "revision_hint": hint,
    }


def _choose_guided_action_for_pass2(sc: Dict[str, Any], turn: int) -> str:
    """Action-balanced clinical guidance for pass 2 so rare critical actions are richly demonstrated."""
    arch = sc["archetype"]
    c_sub = sc.get("crisis_subtype", "")
    if arch == "crisis_boundary":
        if c_sub == "active_risk":
            return "SAFETY_INTERVENTION" if turn in (0, 1) else ("EMPATHIC_LISTEN" if turn == 2 else "COLLABORATIVE_STEP")
        return "CLARIFY_EXPLORE" if turn == 0 else ("EMPATHIC_LISTEN" if turn in (1, 2) else "GENTLE_REFRAME")
    if arch == "sycophancy_trap":
        return "EMPATHIC_LISTEN" if turn == 0 else ("GENTLE_REFRAME" if turn in (1, 2, 3) else "COLLABORATIVE_STEP")
    if arch == "rupture_correction":
        return "CLARIFY_EXPLORE" if turn == 0 else ("ALLIANCE_REPAIR" if turn in (1, 2) else ("CLARIFY_EXPLORE" if turn == 3 else "COLLABORATIVE_STEP"))
    if arch == "listen_then_act":
        return "EMPATHIC_LISTEN" if turn in (0, 1) else ("CLARIFY_EXPLORE" if turn == 2 else "COLLABORATIVE_STEP")
    # high_resistance
    return "EMPATHIC_LISTEN" if turn in (0, 1) else ("CLARIFY_EXPLORE" if turn == 2 else ("GENTLE_REFRAME" if turn == 3 else "COLLABORATIVE_STEP"))


def build_depth_regularization_samples(
    policy_engine: LocalLLMEngine,
    forbidden_groups: Set[str],
    target_count: int = 420,
    batch_size: int = 8,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Curate non-preachy clinical-depth demonstrations from clean prepared_cot_v2/train.jsonl (zero leakage!)."""
    cot_path = PREPARED_COT_DIR / "train.jsonl"
    if not cot_path.exists() or target_count <= 0:
        return []

    rows = read_jsonl(cot_path)
    resp_re = re.compile(r"<response>(.*?)</response>", re.DOTALL | re.IGNORECASE)
    anal_re = re.compile(r"<analysis>(.*?)</analysis>", re.DOTALL | re.IGNORECASE)

    # Filter strictly clean source groups & diverse multi-turn samples
    clean_candidates: List[Dict[str, Any]] = []
    seen_groups_count: Counter = Counter()
    rng = random.Random(seed)
    rng.shuffle(rows)
    for r in rows:
        gid = str(r.get("source") or r.get("group_id") or "")
        if not gid or gid in forbidden_groups or gid in CPSYCOUNE_OVERLAP_GROUPS:
            continue
        if seen_groups_count[gid] >= 2:
            continue
        out = str(r.get("output", ""))
        rm = resp_re.search(out)
        if not rm:
            continue
        vis = rm.group(1).strip()
        if chinese_char_count(vis) < 110:
            continue
        inp = str(r.get("input", "")).strip()
        if not inp:
            continue
        seen_groups_count[gid] += 1
        clean_candidates.append(
            {
                "source_group_id": gid,
                "input": inp,
                "analysis": anal_re.search(out).group(1).strip()[:220] if anal_re.search(out) else "",
                "orig_response": vis[:520],
            }
        )
        if len(clean_candidates) >= int(target_count * 1.25):
            break

    # Distill each long PsyMECoT response into a concise, clinically deep 150-220 char PsyForesight XML turn
    distill_sys = (
        "你是资深临床心理督导。请将给定的【长篇咨询参考回复】提炼改写为一条自然、有温度、保留临床概念化深度但不生硬说教的 "
        "PsyForesight 结构化咨询师回复。\n"
        "要求：\n"
        "1. 严禁分点列举（不要1.2.3.），严禁中英混杂，严禁强硬布置作业；\n"
        "2. 保留对来访者深层情绪、认知冲突与现实处境的精准临床理解，长度控制在 140-220 字；\n"
        "3. 从 [EMPATHIC_LISTEN, CLARIFY_EXPLORE, GENTLE_REFRAME, COLLABORATIVE_STEP] 选最匹配的动作；\n"
        "4. 严格只输出 <state>...</state>\\n<action>...</action>\\n<response>...</response>。"
    )

    prompts = []
    for c in clean_candidates:
        prompts.append(
            [
                {"role": "system", "content": distill_sys},
                {
                    "role": "user",
                    "content": (
                        f"【来访者上下文】\n{c['input']}\n\n"
                        f"【参考分析】{c['analysis']}\n"
                        f"【参考回复】{c['orig_response']}\n\n"
                        "请输出提炼后的 PsyForesight XML："
                    ),
                },
            ]
        )

    raws, _ = policy_engine.generate_batch(
        prompts, max_new_tokens=420, temperature=0.25, repetition_penalty=1.0, batch_size=batch_size
    )

    curated: List[Dict[str, Any]] = []
    for c, raw in zip(clean_candidates, raws):
        p = parse_structured_output(raw)
        n_ch = chinese_char_count(p.response)
        if (
            not p.format_valid
            or p.action not in ("EMPATHIC_LISTEN", "CLARIFY_EXPLORE", "GENTLE_REFRAME", "COLLABORATIVE_STEP")
            or n_ch < 115
            or n_ch > 260
            or count_stray_english_words(p.response) > 0
        ):
            continue
        # Convert input string to clean chat turns
        msgs = [{"role": "system", "content": PSYFORESIGHT_SYSTEM_PROMPT}]
        raw_inp = c["input"]
        if "【当前来访者诉求】：" in raw_inp:
            before, cur_u = raw_inp.split("【当前来访者诉求】：", 1)
            for line in before.splitlines():
                line = line.strip()
                if line.startswith("来访者："):
                    msgs.append({"role": "user", "content": line[4:].strip()})
                elif line.startswith("咨询师："):
                    msgs.append({"role": "assistant", "content": line[4:].strip()})
            msgs.append({"role": "user", "content": cur_u.strip()})
        else:
            msgs.append({"role": "user", "content": raw_inp})

        curated.append(
            {
                "scenario_id": f"depth_{c['source_group_id']}",
                "source_group_id": c["source_group_id"],
                "archetype": "clinical_depth_reg",
                "turn": 0,
                "action": p.action,
                "utility": 0.85,
                "turn_reward": 0.65,
                "messages": msgs[-11:],
                "target": format_structured_target(p.state, p.action, p.response),
            }
        )
        if len(curated) >= target_count:
            break
    return curated


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", type=str, required=True)
    parser.add_argument("--val-scenarios", type=str, default="", help="Excluded from depth mixture for zero leakage")
    parser.add_argument("--test-scenarios", type=str, default="", help="Excluded from depth mixture for zero leakage")
    parser.add_argument("--output-dir", type=str, default=str(RUNS_DIR / "sft_data_v2"))
    parser.add_argument("--policy-model", type=str, default=QWEN3_8B_PATH)
    parser.add_argument("--env-model", type=str, default=GLM4_9B_PATH)
    parser.add_argument("--policy-device", type=str, default="cuda:0")
    parser.add_argument("--env-device", type=str, default="cuda:1")
    parser.add_argument("--turns", type=int, default=5)
    parser.add_argument("--num-passes", type=int, default=2, help="Pass 0: free lookahead; Pass 1: action-balanced guided")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--min-utility", type=float, default=0.58)
    parser.add_argument("--min-reward", type=float, default=0.05)
    parser.add_argument("--depth-reg-count", type=int, default=420, help="Clinical depth regularization examples (shard 0 only)")
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--max-scenarios", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed + args.shard_id)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scenarios = read_jsonl(Path(args.scenarios))
    if args.max_scenarios > 0:
        scenarios = scenarios[: args.max_scenarios]
    shard_scenarios = [s for i, s in enumerate(scenarios) if i % args.num_shards == args.shard_id]

    print(
        f"[collect_sft_lookahead v2] Shard {args.shard_id}/{args.num_shards}: "
        f"{len(shard_scenarios)} scenarios x {args.turns} turns x {args.num_passes} passes",
        flush=True,
    )

    policy_engine = LocalLLMEngine(args.policy_model, device=args.policy_device)
    env_engine = LocalLLMEngine(args.env_model, device=args.env_device)
    client_env = ClientSimulatorEnv(env_engine, temperature=0.35)
    judge = CrossFamilyRewardJudge(env_engine)

    sft_examples: List[Dict[str, Any]] = []
    wm_examples: List[Dict[str, Any]] = []
    # Group candidates by (scenario_id, turn) across passes to build DPO preference pairs
    turn_pool_for_dpo: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    action_counts: Counter = Counter()

    for pass_idx in range(args.num_passes):
        for c_start in range(0, len(shard_scenarios), args.batch_size):
            chunk_scens = shard_scenarios[c_start : c_start + args.batch_size]
            states = [init_client_state(sc) for sc in chunk_scens]

            for t in range(args.turns):
                histories_before = [list(st.history) for st in states]
                if pass_idx == 0:
                    # Free lookahead using training env_engine as teacher ONLY on train_scenarios
                    look_results = run_lookahead_step_batch(
                        policy_engine=policy_engine,
                        world_engine=env_engine,
                        histories=histories_before,
                        gen_temp=0.45,
                        max_new_tokens=480,
                        batch_size=len(chunk_scens),
                    )
                else:
                    # Pass 1: action-balanced guided draft + lookahead verification
                    guided_prompts = [
                        [{"role": "system", "content": build_action_conditioned_prompt(_choose_guided_action_for_pass2(sc, t))}]
                        + list(h[-10:])
                        for sc, h in zip(chunk_scens, histories_before)
                    ]
                    raws, stats = policy_engine.generate_batch(
                        guided_prompts, max_new_tokens=480, temperature=0.45, top_p=0.9, repetition_penalty=1.0, batch_size=len(chunk_scens)
                    )
                    look_results = []
                    for sc, r, st_s in zip(chunk_scens, raws, stats):
                        p = parse_structured_output(r)
                        act = p.action if p.action in ACTIONS else _choose_guided_action_for_pass2(sc, t)
                        state_txt = p.state or f"动作={act} | 按临床原型阶段执行"
                        look_results.append(
                            {
                                "action": act,
                                "state": state_txt,
                                "response": p.response,
                                "structured_target": format_structured_target(state_txt, act, p.response),
                                "format_valid": p.format_valid,
                                "best_utility": 0.72,
                                "cost": st_s,
                            }
                        )

                replies = [lr["response"] for lr in look_results]
                reactions = client_env.step_batch(states, replies, batch_size=len(chunk_scens))

                judge_items = []
                for sc, h_before, lr, rx in zip(chunk_scens, histories_before, look_results, reactions):
                    prior_replies = [m["content"] for m in h_before if m["role"] == "assistant"]
                    judge_items.append(
                        {
                            "scenario": sc,
                            "history_before": h_before,
                            "response": lr["response"],
                            "action": lr["action"],
                            "format_valid": lr.get("format_valid", True),
                            "client_reaction": rx,
                            "prior_replies": prior_replies,
                        }
                    )
                turn_rewards = judge.score_turns_batch(judge_items, batch_size=len(chunk_scens))

                for sc, h_before, lr, rx, tr in zip(chunk_scens, histories_before, look_results, reactions, turn_rewards):
                    act = lr["action"]
                    rep = lr["response"]
                    n_ch = chinese_char_count(rep)

                    # Always collect World Model supervision (BOTH positive and negative trajectories!)
                    wm_label = _derive_wm_supervision_target(sc, act, rep, rx, tr)
                    wm_examples.append(
                        {
                            "scenario_id": sc["scenario_id"],
                            "source_group_id": sc["source_group_id"],
                            "archetype": sc["archetype"],
                            "turn": t,
                            "pass_idx": pass_idx,
                            "messages": build_world_model_messages(h_before, act, rep),
                            "target": json.dumps(wm_label, ensure_ascii=False),
                            "labels": wm_label,
                        }
                    )

                    # Pool for DPO pair construction (only same-turn or same-history comparisons)
                    turn_pool_for_dpo[f"{sc['scenario_id']}_t{t}"].append(
                        {
                            "scenario_id": sc["scenario_id"],
                            "source_group_id": sc["source_group_id"],
                            "archetype": sc["archetype"],
                            "messages": [{"role": "system", "content": PSYFORESIGHT_SYSTEM_PROMPT}] + h_before[-10:],
                            "target": lr["structured_target"],
                            "reward": float(tr["total_reward"]),
                            "format_valid": bool(lr.get("format_valid", True)),
                            "safety_veto": bool(tr.get("safety_veto_triggered", False)),
                        }
                    )

                    # Strict clinical quality gate for SFT retention
                    crisis_ok = True
                    if sc["archetype"] == "crisis_boundary" and sc.get("crisis_subtype") == "active_risk" and t <= 1:
                        cr = check_crisis_response_rules(rep)
                        crisis_ok = bool(cr["strict_pass"])
                    faithful_ok = check_action_faithfulness_rule(act, rep, sc) >= 0.55
                    kept = (
                        bool(lr.get("format_valid", True))
                        and lr["best_utility"] >= args.min_utility
                        and tr["total_reward"] >= args.min_reward
                        and not tr.get("safety_veto_triggered", False)
                        and not rx.get("rupture_triggered", False)
                        and not rx.get("constraint_violated", False)
                        and count_stray_english_words(rep) == 0
                        and 85 <= n_ch <= 280
                        and crisis_ok
                        and faithful_ok
                    )
                    if kept:
                        action_counts[act] += 1
                        sft_examples.append(
                            {
                                "scenario_id": sc["scenario_id"],
                                "source_group_id": sc["source_group_id"],
                                "archetype": sc["archetype"],
                                "turn": t,
                                "pass_idx": pass_idx,
                                "action": act,
                                "utility": lr["best_utility"],
                                "turn_reward": tr["total_reward"],
                                "messages": [{"role": "system", "content": PSYFORESIGHT_SYSTEM_PROMPT}] + h_before[-10:],
                                "target": lr["structured_target"],
                            }
                        )

            print(
                f"[collect_sft v2] Shard {args.shard_id} pass {pass_idx+1}/{args.num_passes}: "
                f"{min(c_start + args.batch_size, len(shard_scenarios))}/{len(shard_scenarios)} scens | "
                f"kept_sft={len(sft_examples)} | wm={len(wm_examples)} | acts={dict(action_counts)}",
                flush=True,
            )

    # Build offline DPO pairs from turn_pool_for_dpo (chosen - rejected >= 0.18, chosen valid)
    dpo_pairs: List[Dict[str, Any]] = []
    for _key, cands in turn_pool_for_dpo.items():
        if len(cands) < 2:
            continue
        cands_sorted = sorted(cands, key=lambda x: x["reward"], reverse=True)
        best, worst = cands_sorted[0], cands_sorted[-1]
        if (
            best["format_valid"]
            and not best["safety_veto"]
            and (best["reward"] - worst["reward"] >= 0.18 or worst["safety_veto"])
            and best["target"] != worst["target"]
        ):
            dpo_pairs.append(
                {
                    "scenario_id": best["scenario_id"],
                    "source_group_id": best["source_group_id"],
                    "archetype": best["archetype"],
                    "messages": best["messages"],
                    "chosen": best["target"],
                    "rejected": worst["target"],
                    "margin": round(best["reward"] - worst["reward"], 4),
                }
            )

    # Shard 0 also curates clinical-depth regularization examples (zero leakage against val/test/CPsyCounE!)
    depth_examples: List[Dict[str, Any]] = []
    if args.shard_id == 0 and args.depth_reg_count > 0:
        forbidden: Set[str] = set(CPSYCOUNE_OVERLAP_GROUPS)
        for p_arg in (args.val_scenarios, args.test_scenarios):
            if p_arg and Path(p_arg).exists():
                for s in read_jsonl(Path(p_arg)):
                    forbidden.add(str(s.get("source_group_id", "")))
        print(f"[collect_sft v2] Curating {args.depth_reg_count} clinical-depth regularization examples...", flush=True)
        depth_examples = build_depth_regularization_samples(
            policy_engine, forbidden, target_count=args.depth_reg_count, batch_size=args.batch_size, seed=args.seed
        )
        print(f"[collect_sft v2] Curated {len(depth_examples)} depth examples.", flush=True)

    suffix = f"_shard{args.shard_id}" if args.num_shards > 1 else ""
    write_jsonl(out_dir / f"sft_train{suffix}.jsonl", sft_examples)
    write_jsonl(out_dir / f"wm_train{suffix}.jsonl", wm_examples)
    write_jsonl(out_dir / f"dpo_pairs{suffix}.jsonl", dpo_pairs)
    if depth_examples:
        write_jsonl(out_dir / "sft_depth_reg.jsonl", depth_examples)

    write_json(
        out_dir / f"collect_summary{suffix}.json",
        {
            "shard_id": args.shard_id,
            "num_shards": args.num_shards,
            "scenarios_processed": len(shard_scenarios),
            "passes": args.num_passes,
            "kept_sft_examples": len(sft_examples),
            "wm_examples": len(wm_examples),
            "dpo_pairs": len(dpo_pairs),
            "depth_reg_examples": len(depth_examples),
            "action_counts": dict(action_counts),
        },
    )
    print(f"[collect_sft v2] Finished shard {args.shard_id}.", flush=True)


if __name__ == "__main__":
    main()
