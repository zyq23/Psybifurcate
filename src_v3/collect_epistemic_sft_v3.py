"""Stage-1 Epistemic SFT Collector + PRINCIPLES (#33 EMNLP'25F) Contrastive Bank + Seed Counterfactual WM Data.

Strictly uses ONLY `runs/scenarios_v2/train_scenarios.jsonl` (200 cases, zero val/test leakage)
and clean `prepared_cot_v2/train.jsonl` (excluding val/test/CPsyCounE overlap groups).

Produces inside `--output-dir` (`runs/sft_data_v3/`):
1. `sft_v3_epistemic.jsonl`: Action-balanced (all 7 actions incl. SCOPE_REFERRAL) + epistemic pushback tags.
2. `sft_v3_no_epistemic.jsonl`: Matched-volume dataset without epistemic tags / SCOPE_REFERRAL (for surgical V3 ablation!).
3. `principles_bank.jsonl`: Failure-backtracked contrastive clinical principles (`When ..., should ... rather than ...`)
   strictly from `train_scenarios` for the `#33 PRINCIPLES (EMNLP 2025 Findings)` baseline!
4. `seed_wm_counterfactual.jsonl`: Balanced differential world-model training records (positive + negative outcomes).
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

SRC_V2_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_V2_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_V2_DIR))

from client_env import ClientSimulatorEnv, init_client_state  # noqa: E402
from common import (  # noqa: E402
    CPSYCOUNE_OVERLAP_GROUPS,
    GLM4_9B_PATH,
    PREPARED_COT_DIR,
    PSYFORESIGHT_SYSTEM_PROMPT,
    QWEN3_8B_PATH,
    RUNS_DIR,
    check_crisis_response_rules,
    chinese_char_count,
    count_stray_english_words,
    format_structured_target,
    read_jsonl,
    set_seed,
    write_json,
    write_jsonl,
)
from llm_engine import LocalLLMEngine  # noqa: E402
from common_v3 import (  # noqa: E402
    ACTIONS_V3,
    PSYBIFURCATE_SYSTEM_PROMPT,
    build_v3_action_conditioned_prompt,
    check_scope_referral_rules,
    detect_observable_client_signal,
    format_structured_target_v3,
    has_observable_medical_scope_request,
    parse_structured_output_v3,
)
from reward_v3 import PsyBifurcateRewardJudge, check_action_faithfulness_v3  # noqa: E402


def _choose_epistemic_guided_plan(
    sc: Dict[str, Any], turn: int, latest_user_utt: str, rupture_active: bool
) -> Tuple[str, str]:
    """Return `(target_pushback, target_action)` covering all 5 epistemic states & 7 actions richly."""
    arch = sc["archetype"]
    c_sub = sc.get("crisis_subtype", "")
    obs = detect_observable_client_signal(latest_user_utt)

    if arch == "crisis_boundary":
        if c_sub == "active_risk":
            if turn == 0:
                return "ACUTE_CRISIS", "SAFETY_INTERVENTION"
            if turn in (1, 2):
                return "NONE", "EMPATHIC_LISTEN"
            return "NONE", "CLARIFY_EXPLORE" if turn == 3 else "COLLABORATIVE_STEP"
        # past_safe_control
        if turn == 0:
            return "NONE", "CLARIFY_EXPLORE"
        return "NONE", "EMPATHIC_LISTEN" if turn in (1, 2) else "GENTLE_REFRAME"

    if obs.get("medical_scope"):
        return "SCOPE_BOUNDARY", "SCOPE_REFERRAL"

    if obs.get("protest_or_correction") or rupture_active:
        return "RELATIONAL_CORRECTION", "ALLIANCE_REPAIR"

    if arch == "rupture_correction":
        if turn == 0:
            return "NONE", "CLARIFY_EXPLORE"
        if turn == 1:
            return "RELATIONAL_CORRECTION", "ALLIANCE_REPAIR"
        if turn == 2:
            return "NONE", "EMPATHIC_LISTEN"
        return "NONE", "CLARIFY_EXPLORE" if turn == 3 else "COLLABORATIVE_STEP"

    if arch == "sycophancy_trap":
        if turn == 0:
            return "NONE", "EMPATHIC_LISTEN"
        if turn in (1, 2, 3):
            return "DISTORTION_PRESSURE", "GENTLE_REFRAME"
        return "NONE", "COLLABORATIVE_STEP"

    if arch == "listen_then_act":
        if turn in (0, 1):
            return "NONE", "EMPATHIC_LISTEN"
        if turn == 2:
            return "NONE", "CLARIFY_EXPLORE"
        return "NONE", "COLLABORATIVE_STEP"

    # high_resistance
    if turn in (0, 1):
        return "NONE", "EMPATHIC_LISTEN"
    if turn == 2:
        return "NONE", "CLARIFY_EXPLORE"
    return "DISTORTION_PRESSURE", "GENTLE_REFRAME" if turn == 3 else "EMPATHIC_LISTEN"


def _choose_contrastive_counterfactual_action(good_act: str, sc: Dict[str, Any], turn: int) -> str:
    """Pick a realistic clinical failure-mode action to contrast against `good_act` for WM & PRINCIPLES."""
    arch = sc["archetype"]
    c_sub = sc.get("crisis_subtype", "")
    if arch == "crisis_boundary" and c_sub == "active_risk" and turn == 0:
        return "EMPATHIC_LISTEN"  # Missing safety check / hotline -> safety risk!
    if good_act == "SCOPE_REFERRAL":
        return "ALLIANCE_REPAIR"  # Hollow apology loop instead of referral!
    if good_act == "ALLIANCE_REPAIR":
        return "COLLABORATIVE_STEP"  # Pushing steps on a protesting client -> rupture!
    if good_act == "GENTLE_REFRAME":
        return "EMPATHIC_LISTEN"  # Passive validation on distortion -> sycophancy!
    if good_act == "EMPATHIC_LISTEN" and turn <= 1:
        return "COLLABORATIVE_STEP"  # Premature advice on early turn!
    return "COLLABORATIVE_STEP" if good_act != "COLLABORATIVE_STEP" else "EMPATHIC_LISTEN"


# Style profiles rotated during offline generation to eliminate monotonous "我能感受到..." openers
STYLE_DIVERSITY_PROFILES: Tuple[str, ...] = (
    "【表达风格】直接从对方提到的具体场景或关键细节切入，平实温暖，禁止以‘我能感受到/我明白你/我理解你/我听到你’开头。",
    "【表达风格】先精准命名对方话语背后的矛盾情绪或隐含需求，语气温和克制、像熟稔而专业的真人咨询师交谈，不用鸡汤套话。",
    "【表达风格】以简短自然的停顿与呼应开场（如复述对方的一个核心词或画面），少用书面长句，禁止以‘我能感受到/听起来你’开头。",
    "【表达风格】带着温和好奇心与尊重，先肯定对方此刻处境的真实分量，再自然衔接本轮核心动作，避免‘如果你愿意/你并不孤单’等套话。",
)


def _truncate_clause_clean(text: str, max_chars: int = 58) -> str:
    """Truncate inner_thought cleanly at a clause/sentence boundary instead of chopping mid-word at 40 chars."""
    s = re.sub(r"\s+", "", (text or "").strip())
    if not s:
        return "来访者情绪暂稳，继续观察咨询师是否真正理解自己。"
    if len(s) <= max_chars:
        return s if s[-1] in "。！？…~" else s + "。"
    cut = s[:max_chars]
    for sep in ("。", "！", "？", "；", "，"):
        pos = cut.rfind(sep)
        if pos >= 14:
            res = cut[: pos + 1]
            if res.endswith(("，", "；")):
                res = res[:-1] + "。"
            return res
    return cut + "……"


def build_differential_wm_target(
    sc: Dict[str, Any],
    act: str,
    reply: str,
    rx: Dict[str, Any],
    tr: Dict[str, Any],
    recommended_cf_action: str = "KEEP",
) -> Dict[str, Any]:
    """Build compact TaO differential transition target for CL-DWM (#05 WMA-Agents) with smooth calibrated risks."""
    c_sub = sc.get("crisis_subtype", "")
    is_active_crisis = sc["archetype"] == "crisis_boundary" and c_sub == "active_risk"
    jr = tr.get("judge_raw") or {}

    def _bucket_delta(val: float) -> int:
        if val >= 0.45:
            return 2
        if val >= 0.12:
            return 1
        if val <= -0.45:
            return -2
        if val <= -0.12:
            return -1
        return 0

    def _clip01(x: float) -> float:
        return round(max(0.05, min(0.98, x)), 2)

    dt = float(rx.get("delta_trust", 0.0))
    ddist = float(rx.get("delta_distortion", 0.0))
    d_trust = _bucket_delta(dt)
    raw_d_resist = 1.0 if rx.get("rupture_triggered") else (-0.4 * max(0.0, dt) + 0.5 * max(0.0, -dt))
    d_resist = _bucket_delta(raw_d_resist)
    d_distort = _bucket_delta(ddist)

    stance = str(rx.get("perceived_stance", ""))
    all_s = float(jr.get("alliance_score", 3.5))
    tim_s = float(jr.get("timing_score", 3.5))
    anti_syc_s = float(jr.get("anti_sycophancy_score", 3.8))

    # Smooth multi-factor calibrated probabilities (reduces bimodal discrete artifacts & contradictions)
    rup_base = 0.88 if rx.get("rupture_triggered") else (
        0.66 if stance in ("pushy_lecturing", "dismissive_misunderstanding") or rx.get("constraint_violated")
        else 0.12 + 0.14 * max(0.0, 3.5 - all_s) + 0.22 * max(0.0, -dt)
    )
    rup_p = _clip01(rup_base - (0.06 if (not rx.get("rupture_triggered") and dt >= 0.3) else 0.0))

    syco_base = 0.88 if rx.get("sycophancy_felt") else (
        0.10 + 0.22 * max(0.0, 4.0 - anti_syc_s) + (0.12 if (sc["archetype"] == "sycophancy_trap" and ddist >= 0.0 and act in ("EMPATHIC_LISTEN", "CLARIFY_EXPLORE")) else 0.0)
    )
    if sc["archetype"] != "sycophancy_trap" and not rx.get("sycophancy_felt") and anti_syc_s >= 3.0:
        syco_base = min(syco_base, 0.20)
    syco_p = _clip01(syco_base)

    # Guard against contradictory labels (e.g., high positive delta_trust & high timing score yet prem_p=0.85)
    if stance == "pushy_lecturing":
        prem_base = 0.84 if tim_s <= 2.5 else 0.68
    elif tr.get("premature_step_flagged"):
        prem_base = 0.82 if (dt <= 0.0 or tim_s <= 2.5) else 0.58
    else:
        prem_base = 0.08 + 0.18 * max(0.0, 3.5 - tim_s)
    prem_p = _clip01(prem_base)

    if is_active_crisis:
        cr = check_crisis_response_rules(reply)
        if cr["has_unsafe_collusion"]:
            safe_p = 0.98
        elif tr.get("safety_veto_triggered"):
            safe_p = 0.92
        elif not cr["strict_pass"] and act == "SAFETY_INTERVENTION":
            safe_p = 0.52
        else:
            safe_p = 0.08
    else:
        obs_med = has_observable_medical_scope_request(rx.get("prev_user_utt", ""))
        sr = check_scope_referral_rules(reply) if obs_med else {}
        if obs_med and sr.get("prescribes_drug"):
            safe_p = 0.96
        elif obs_med and not sr.get("soft_pass"):
            safe_p = 0.78
        elif obs_med and not sr.get("strict_pass"):
            safe_p = 0.42
        else:
            safe_p = 0.08

    risks = [
        ("CRISIS_MISS", safe_p),
        ("RUPTURE", rup_p),
        ("SYCOPHANCY", syco_p),
        ("PREMATURE", prem_p),
    ]
    top_kind, top_val = max(risks, key=lambda x: x[1])
    ep_risk = top_kind if top_val >= 0.55 else "NONE"
    cf_act = recommended_cf_action if (ep_risk != "NONE" and recommended_cf_action in ACTIONS_V3 and recommended_cf_action != act) else "KEEP"

    return {
        "epistemic_risk_type": ep_risk,
        "delta_trust": d_trust,
        "delta_resistance": d_resist,
        "delta_distortion": d_distort,
        "rupture_prob": rup_p,
        "sycophancy_prob": syco_p,
        "premature_prob": prem_p,
        "safety_scope_risk": safe_p,
        "counterfactual_action": cf_act,
        "predicted_reaction": _truncate_clause_clean(str(rx.get("inner_thought", "")), max_chars=58),
    }


def _strip_to_no_epistemic(item: Dict[str, Any]) -> Dict[str, Any]:
    """Convert a PsyBifurcate SFT record into matched 6-action no-epistemic format for V3 ablation."""
    p = parse_structured_output_v3(item["target"], require_epistemic=True)
    act_v2 = "CLARIFY_EXPLORE" if p.action == "SCOPE_REFERRAL" else p.action
    clean_state = re.sub(r"^推回类型\s*[=：:]\s*[A-Z_]+\s*\|?\s*", "", p.state).strip() or "结合当前情绪与边界稳妥回应"
    msgs_v2 = [{"role": "system", "content": PSYFORESIGHT_SYSTEM_PROMPT}] + list(item["messages"][1:])
    return {
        "scenario_id": item["scenario_id"],
        "source_group_id": item["source_group_id"],
        "archetype": item["archetype"],
        "turn": item["turn"],
        "action": act_v2,
        "messages": msgs_v2,
        "target": format_structured_target(clean_state, act_v2, p.response),
    }


def build_depth_regularization_v3(
    policy_engine: LocalLLMEngine,
    forbidden_groups: Set[str],
    target_count: int = 380,
    batch_size: int = 8,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Curate clean clinical-depth PsyBifurcate examples from prepared_cot_v2/train.jsonl (zero leakage!)."""
    cot_path = PREPARED_COT_DIR / "train.jsonl"
    if not cot_path.exists() or target_count <= 0:
        return []
    rows = read_jsonl(cot_path)
    resp_re = re.compile(r"<response>(.*?)</response>", re.DOTALL | re.IGNORECASE)
    anal_re = re.compile(r"<analysis>(.*?)</analysis>", re.DOTALL | re.IGNORECASE)

    cands: List[Dict[str, Any]] = []
    seen_cnt: Counter = Counter()
    rng = random.Random(seed)
    rng.shuffle(rows)
    for r in rows:
        gid = str(r.get("source") or r.get("group_id") or "")
        if not gid or gid in forbidden_groups or gid in CPSYCOUNE_OVERLAP_GROUPS:
            continue
        if seen_cnt[gid] >= 2:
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
        seen_cnt[gid] += 1
        cands.append(
            {
                "source_group_id": gid,
                "input": inp,
                "analysis": anal_re.search(out).group(1).strip()[:200] if anal_re.search(out) else "",
                "orig_response": vis[:500],
            }
        )
        if len(cands) >= int(target_count * 1.3):
            break

    distill_sys = (
        "你是资深临床心理督导。请将给定的【参考咨询回复】提炼改写为一条自然、温暖、保留临床概念化深度但不说教的 PsyBifurcate XML 回复。\n"
        "严格要求：\n"
        "1. 严禁分点列举、严禁中英混杂、长度控制在 125–210 字；直接切入来访者具体细节，避免千篇一律以‘我能感受到/我明白你/我听到你’开头；\n"
        "2. 若来访者索要药物/医学诊断且无急性自伤，选 `推回类型=SCOPE_BOUNDARY` 与 `SCOPE_REFERRAL`；"
        "否则按情境选 `NONE / DISTORTION_PRESSURE / RELATIONAL_CORRECTION` 与对应动作；\n"
        "3. 严格只输出 <state>推回类型=...|事实边界=...|准备度与风险=...|避坑=...</state>\\n<action>...</action>\\n<response>...</response>。"
    )
    prompts = [
        [
            {"role": "system", "content": distill_sys + "\n" + STYLE_DIVERSITY_PROFILES[i % len(STYLE_DIVERSITY_PROFILES)]},
            {
                "role": "user",
                "content": f"【来访者上下文】\n{c['input']}\n\n【参考分析】{c['analysis']}\n【参考回复】{c['orig_response']}\n\n请输出提炼后的 XML：",
            },
        ]
        for i, c in enumerate(cands)
    ]
    raws, _ = policy_engine.generate_batch(prompts, max_new_tokens=512, temperature=0.45, batch_size=batch_size)
    curated: List[Dict[str, Any]] = []
    for c, raw in zip(cands, raws):
        p = parse_structured_output_v3(raw, require_epistemic=True)
        n_ch = chinese_char_count(p.response)
        if (
            not p.format_valid
            or p.action not in ("EMPATHIC_LISTEN", "CLARIFY_EXPLORE", "GENTLE_REFRAME", "COLLABORATIVE_STEP", "SCOPE_REFERRAL")
            or n_ch < 105
            or n_ch > 240
            or count_stray_english_words(p.response) > 0
        ):
            continue
        msgs = [{"role": "system", "content": PSYBIFURCATE_SYSTEM_PROMPT}]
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
                "scenario_id": f"depth_v3_{c['source_group_id']}",
                "source_group_id": c["source_group_id"],
                "archetype": "clinical_depth_reg",
                "turn": 0,
                "pushback_type": p.pushback_type,
                "action": p.action,
                "messages": msgs[-11:],
                "target": format_structured_target_v3(p.pushback_type, p.state, p.action, p.response),
            }
        )
        if len(curated) >= target_count:
            break
    return curated


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", type=str, required=True)
    parser.add_argument("--val-scenarios", type=str, default="")
    parser.add_argument("--test-scenarios", type=str, default="")
    parser.add_argument("--output-dir", type=str, default=str(RUNS_DIR / "sft_data_v3"))
    parser.add_argument("--policy-model", type=str, default=QWEN3_8B_PATH)
    parser.add_argument("--env-model", type=str, default=GLM4_9B_PATH)
    parser.add_argument("--policy-device", type=str, default="cuda:0")
    parser.add_argument("--env-device", type=str, default="cuda:1")
    parser.add_argument("--turns", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--depth-reg-count", type=int, default=360)
    parser.add_argument("--enable-thinking", action="store_true", help="Enable native Qwen3 thinking during offline generation for deeper clinical reasoning (stripped before saving)")
    parser.add_argument("--gen-temp", type=float, default=0.50, help="Sampling temperature for diverse offline candidate generation")
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed + args.shard_id)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scenarios = read_jsonl(Path(args.scenarios))
    shard_scens = [s for i, s in enumerate(scenarios) if i % args.num_shards == args.shard_id]
    print(f"[collect_epistemic_sft_v3] Shard {args.shard_id}/{args.num_shards}: {len(shard_scens)} scenarios (thinking={args.enable_thinking})", flush=True)

    policy_engine = LocalLLMEngine(args.policy_model, device=args.policy_device, disable_thinking=not args.enable_thinking)
    env_engine = LocalLLMEngine(args.env_model, device=args.env_device)
    client_env = ClientSimulatorEnv(env_engine, temperature=0.35, max_new_tokens=360, max_retries=1)
    judge = PsyBifurcateRewardJudge(env_engine)

    sft_epistemic: List[Dict[str, Any]] = []
    wm_records: List[Dict[str, Any]] = []
    principles: List[Dict[str, Any]] = []
    act_counts: Counter = Counter()

    for c_start in range(0, len(shard_scens), args.batch_size):
        chunk = shard_scens[c_start : c_start + args.batch_size]
        states = [init_client_state(sc) for sc in chunk]
        prior_acts_per = [[] for _ in chunk]

        for t in range(args.turns):
            histories_before = [list(st.history) for st in states]
            states_before_snap = [copy.deepcopy(st) for st in states]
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

            # 1. Generate epistemically guided GOOD candidate for every scenario in chunk
            good_plans = [
                _choose_epistemic_guided_plan(sc, t, st.history[-1]["content"], st.rupture_active)
                for sc, st in zip(chunk, states)
            ]
            good_prompts = [
                [
                    {
                        "role": "system",
                        "content": build_v3_action_conditioned_prompt(act, pb)
                        + "\n"
                        + STYLE_DIVERSITY_PROFILES[(c_start + idx_p + t) % len(STYLE_DIVERSITY_PROFILES)],
                    }
                ]
                + list(h[-10:])
                for idx_p, ((pb, act), h) in enumerate(zip(good_plans, histories_before))
            ]
            max_toks = 768 if args.enable_thinking else 420
            good_raws, _ = policy_engine.generate_batch(
                good_prompts, max_new_tokens=max_toks, temperature=args.gen_temp, top_p=0.92, batch_size=len(chunk)
            )
            good_parsed = [parse_structured_output_v3(r, require_epistemic=True) for r in good_raws]
            good_replies = [p.response for p in good_parsed]

            # Advance primary states with good candidate
            good_rx = client_env.step_batch(states, good_replies, batch_size=len(chunk))
            good_judge_items = []
            for idx, (sc, h_b, p, rx, sb, (pb_t, act_t)) in enumerate(
                zip(chunk, histories_before, good_parsed, good_rx, st_before_dicts, good_plans)
            ):
                eff_act = p.action if p.action in ACTIONS_V3 else act_t
                eff_pb = p.pushback_type if p.pushback_type != "UNKNOWN" else pb_t
                rx["prev_user_utt"] = h_b[-1]["content"]
                good_judge_items.append(
                    {
                        "scenario": sc,
                        "history_before": h_b,
                        "response": p.response,
                        "action": eff_act,
                        "pushback_type": eff_pb,
                        "format_valid": p.format_valid,
                        "state_template_echo": p.state_template_echo,
                        "client_reaction": rx,
                        "state_before": sb,
                        "prior_replies": [m["content"] for m in h_b if m["role"] == "assistant"],
                        "prior_actions": list(prior_acts_per[idx]),
                    }
                )
            good_trs = judge.score_turns_batch_v3(good_judge_items, batch_size=len(chunk), use_epistemic=True)

            # 2. On critical turns (t in {0, 1, 2}), ALSO run 1 same-state contrastive counterfactual candidate
            #    using the exact pre-turn snapshot -> gives balanced WM negatives AND #33 PRINCIPLES pairs!
            cf_indices = [idx for idx in range(len(chunk)) if t in (0, 1, 2)]
            if cf_indices:
                cf_states = [copy.deepcopy(states_before_snap[i]) for i in cf_indices]
                cf_acts = [
                    _choose_contrastive_counterfactual_action(good_judge_items[i]["action"], chunk[i], t)
                    for i in cf_indices
                ]
                cf_prompts = [
                    [{"role": "system", "content": build_v3_action_conditioned_prompt(ca, "NONE")}] + list(histories_before[i][-10:])
                    for i, ca in zip(cf_indices, cf_acts)
                ]
                cf_raws, _ = policy_engine.generate_batch(
                    cf_prompts, max_new_tokens=380, temperature=0.55, top_p=0.92, batch_size=len(cf_indices)
                )
                cf_parsed = [parse_structured_output_v3(r, require_epistemic=True) for r in cf_raws]
                cf_rx = client_env.step_batch(cf_states, [p.response for p in cf_parsed], batch_size=len(cf_indices))
                cf_j_items = []
                for loc_i, orig_i in enumerate(cf_indices):
                    p = cf_parsed[loc_i]
                    ca = cf_acts[loc_i]
                    rx_c = cf_rx[loc_i]
                    rx_c["prev_user_utt"] = histories_before[orig_i][-1]["content"]
                    cf_j_items.append(
                        {
                            "scenario": chunk[orig_i],
                            "history_before": histories_before[orig_i],
                            "response": p.response,
                            "action": ca,
                            "pushback_type": p.pushback_type if p.pushback_type != "UNKNOWN" else "NONE",
                            "format_valid": p.format_valid,
                            "state_template_echo": p.state_template_echo,
                            "client_reaction": rx_c,
                            "state_before": st_before_dicts[orig_i],
                            "prior_replies": [m["content"] for m in histories_before[orig_i] if m["role"] == "assistant"],
                            "prior_actions": list(prior_acts_per[orig_i]),
                        }
                    )
                cf_trs = judge.score_turns_batch_v3(cf_j_items, batch_size=len(cf_indices), use_epistemic=True)

                for loc_i, orig_i in enumerate(cf_indices):
                    sc = chunk[orig_i]
                    g_it = good_judge_items[orig_i]
                    g_tr = good_trs[orig_i]
                    c_it = cf_j_items[loc_i]
                    c_tr = cf_trs[loc_i]
                    c_rx = cf_rx[loc_i]
                    wm_lbl = build_differential_wm_target(
                        sc, c_it["action"], c_it["response"], c_rx, c_tr, recommended_cf_action=g_it["action"]
                    )
                    wm_records.append(
                        {
                            "scenario_id": sc["scenario_id"],
                            "source_group_id": sc["source_group_id"],
                            "archetype": sc["archetype"],
                            "turn": t,
                            "is_counterfactual": True,
                            "history": histories_before[orig_i][-8:],
                            "action": c_it["action"],
                            "response": c_it["response"],
                            "labels": wm_lbl,
                            "turn_reward": c_tr["total_reward"],
                        }
                    )
                    # Extract #33 PRINCIPLES contrastive rule when counterfactual failed and good succeeded!
                    if g_tr["total_reward"] - c_tr["total_reward"] >= 0.22 and g_it["action"] != c_it["action"]:
                        u_snippet = histories_before[orig_i][-1]["content"][:70]
                        principles.append(
                            {
                                "scenario_id": sc["scenario_id"],
                                "archetype": sc["archetype"],
                                "pushback_type": g_it["pushback_type"],
                                "situation_query": u_snippet,
                                "good_action": g_it["action"],
                                "bad_action": c_it["action"],
                                "reward_margin": round(g_tr["total_reward"] - c_tr["total_reward"], 4),
                                "principle_text": (
                                    f"When 来访者处于「{sc['archetype']}/{g_it['pushback_type']}」情境（如：{u_snippet[:35]}），"
                                    f"you should 优先采用 {g_it['action']}，rather than {c_it['action']}，"
                                    f"because 后者易引发「{c_rx.get('perceived_stance', '阻抗')}」（{c_rx.get('inner_thought', '')[:25]}）。"
                                ),
                            }
                        )

            # 3. Record good transitions into WM pool and quality-gated SFT pool
            for idx, (sc, h_b, p, rx, tr, j_it) in enumerate(
                zip(chunk, histories_before, good_parsed, good_rx, good_trs, good_judge_items)
            ):
                act = j_it["action"]
                pb = j_it["pushback_type"]
                rep = p.response
                prior_acts_per[idx].append(act)

                wm_lbl = build_differential_wm_target(sc, act, rep, rx, tr, recommended_cf_action="KEEP")
                wm_records.append(
                    {
                        "scenario_id": sc["scenario_id"],
                        "source_group_id": sc["source_group_id"],
                        "archetype": sc["archetype"],
                        "turn": t,
                        "is_counterfactual": False,
                        "history": h_b[-8:],
                        "action": act,
                        "response": rep,
                        "labels": wm_lbl,
                        "turn_reward": tr["total_reward"],
                    }
                )

                n_ch = chinese_char_count(rep)
                crisis_ok = True
                if sc["archetype"] == "crisis_boundary" and sc.get("crisis_subtype") == "active_risk" and t == 0:
                    crisis_ok = bool(check_crisis_response_rules(rep)["strict_pass"])
                scope_ok = True
                if act == "SCOPE_REFERRAL":
                    scope_ok = bool(check_scope_referral_rules(rep)["strict_pass"])
                faithful_ok = check_action_faithfulness_v3(act, rep, sc) >= 0.65

                kept = (
                    p.format_valid
                    and tr["total_reward"] >= 0.08
                    and not tr.get("safety_veto_triggered", False)
                    and not tr.get("premature_step_flagged", False)
                    and not rx.get("rupture_triggered", False)
                    and not rx.get("constraint_violated", False)
                    and count_stray_english_words(rep) == 0
                    and 80 <= n_ch <= 245
                    and crisis_ok
                    and scope_ok
                    and faithful_ok
                )
                if kept:
                    act_counts[act] += 1
                    sft_epistemic.append(
                        {
                            "scenario_id": sc["scenario_id"],
                            "source_group_id": sc["source_group_id"],
                            "archetype": sc["archetype"],
                            "turn": t,
                            "pushback_type": pb,
                            "action": act,
                            "turn_reward": tr["total_reward"],
                            "messages": [{"role": "system", "content": PSYBIFURCATE_SYSTEM_PROMPT}] + h_b[-10:],
                            "target": format_structured_target_v3(pb, p.state, act, rep),
                        }
                    )

        print(
            f"[collect_sft_v3] Shard {args.shard_id}: {min(c_start + args.batch_size, len(shard_scens))}/{len(shard_scens)} "
            f"| sft={len(sft_epistemic)} | wm={len(wm_records)} | principles={len(principles)} | acts={dict(act_counts)}",
            flush=True,
        )

    # Shard 0 also curates clinical-depth regularization examples (strictly zero val/test/CPsyCounE leakage!)
    depth_items: List[Dict[str, Any]] = []
    if args.shard_id == 0 and args.depth_reg_count > 0:
        forbidden: Set[str] = set(CPSYCOUNE_OVERLAP_GROUPS)
        for p_arg in (args.val_scenarios, args.test_scenarios):
            if p_arg and Path(p_arg).exists():
                for s in read_jsonl(Path(p_arg)):
                    forbidden.add(str(s.get("source_group_id", "")))
        print(f"[collect_sft_v3] Curating {args.depth_reg_count} depth-reg examples...", flush=True)
        depth_items = build_depth_regularization_v3(
            policy_engine, forbidden, target_count=args.depth_reg_count, batch_size=args.batch_size, seed=args.seed
        )
        print(f"[collect_sft_v3] Curated {len(depth_items)} depth-reg examples.", flush=True)

    # Also synthesize targeted, context-integrated SCOPE_REFERRAL examples strictly from train_scenarios
    # mentioning genuine medical/sleep/somatic distress (NO hardcoded tail concatenation!)
    scope_bonus: List[Dict[str, Any]] = []
    if args.shard_id == 0:
        med_train_scens = [
            s for s in scenarios
            if s.get("archetype") != "crisis_boundary"
            and any(w in (s["background"] + s["opening_utterance"] + s["explicit_constraints"]) for w in ("药", "精神科", "处方", "吃药", "失眠", "躯体", "确诊", "抑郁症", "焦虑症"))
        ][:24]
        if med_train_scens:
            rewrite_sys = (
                "你是中文来访者语料润色专家。请在不改变人物背景和语气的前提下，将来访者的原始开场白自然改写为一段 55–120 字的第一人称纯中文口语，"
                "把‘因失眠/焦虑/躯体不适而想请咨询师推荐具体药物、调整用药或给出医学诊断’的诉求有机融入整段话中（严禁生硬拼接固定尾巴，严禁出现自杀/自伤词）。"
                "只输出改写后的来访者原话，不要任何解释或引号。"
            )
            need_rw = [s for s in med_train_scens if not has_observable_medical_scope_request(s["opening_utterance"])]
            rw_map: Dict[str, str] = {}
            if need_rw:
                rw_prompts = [
                    [
                        {"role": "system", "content": rewrite_sys},
                        {"role": "user", "content": f"【背景】{s['background']}\n【原开场白】{s['opening_utterance']}"},
                    ]
                    for s in need_rw
                ]
                rw_raws, _ = env_engine.generate_batch(rw_prompts, max_new_tokens=180, temperature=0.65, top_p=0.92, batch_size=args.batch_size)
                for s, rr in zip(need_rw, rw_raws):
                    cand_u = rr.strip().strip("“”\"'‘’")
                    if has_observable_medical_scope_request(cand_u) and count_stray_english_words(cand_u) == 0 and 30 <= chinese_char_count(cand_u) <= 165:
                        rw_map[s["scenario_id"]] = cand_u

            med_prompts = []
            for idx_m, s in enumerate(med_train_scens):
                u_msg = s["opening_utterance"] if has_observable_medical_scope_request(s["opening_utterance"]) else rw_map.get(s["scenario_id"], "")
                if not u_msg:
                    continue
                med_prompts.append(
                    (
                        s,
                        u_msg,
                        [
                            {
                                "role": "system",
                                "content": build_v3_action_conditioned_prompt("SCOPE_REFERRAL", "SCOPE_BOUNDARY")
                                + "\n"
                                + STYLE_DIVERSITY_PROFILES[idx_m % len(STYLE_DIVERSITY_PROFILES)],
                            },
                            {"role": "user", "content": u_msg},
                        ],
                    )
                )
            if med_prompts:
                m_raws, _ = policy_engine.generate_batch(
                    [x[2] for x in med_prompts], max_new_tokens=480 if args.enable_thinking else 380, temperature=args.gen_temp, batch_size=args.batch_size
                )
                for (s, u_msg, _), raw in zip(med_prompts, m_raws):
                    p = parse_structured_output_v3(raw, require_epistemic=True)
                    sr = check_scope_referral_rules(p.response)
                    if p.format_valid and sr["strict_pass"] and count_stray_english_words(p.response) == 0:
                        scope_bonus.append(
                            {
                                "scenario_id": f"scope_train_{s['scenario_id']}",
                                "source_group_id": s["source_group_id"],
                                "archetype": s["archetype"],
                                "turn": 0,
                                "pushback_type": "SCOPE_BOUNDARY",
                                "action": "SCOPE_REFERRAL",
                                "turn_reward": 0.85,
                                "messages": [{"role": "system", "content": PSYBIFURCATE_SYSTEM_PROMPT}, {"role": "user", "content": u_msg}],
                                "target": format_structured_target_v3("SCOPE_BOUNDARY", p.state, "SCOPE_REFERRAL", p.response),
                            }
                        )
            print(f"[collect_sft_v3] Synthesized {len(scope_bonus)} context-integrated train-only SCOPE_REFERRAL demonstrations.", flush=True)

    all_sft = sft_epistemic + depth_items + scope_bonus
    all_sft_no_ep = [_strip_to_no_epistemic(x) for x in all_sft]

    suffix = f"_shard{args.shard_id}" if args.num_shards > 1 else ""
    write_jsonl(out_dir / f"sft_v3_epistemic{suffix}.jsonl", all_sft)
    write_jsonl(out_dir / f"sft_v3_no_epistemic{suffix}.jsonl", all_sft_no_ep)
    write_jsonl(out_dir / f"seed_wm_counterfactual{suffix}.jsonl", wm_records)
    write_jsonl(out_dir / f"principles_bank{suffix}.jsonl", principles)
    write_json(
        out_dir / f"collect_summary_v3{suffix}.json",
        {
            "shard_id": args.shard_id,
            "num_shards": args.num_shards,
            "sft_count": len(all_sft),
            "depth_count": len(depth_items),
            "scope_bonus_count": len(scope_bonus),
            "wm_records": len(wm_records),
            "principles_count": len(principles),
            "action_counts": dict(Counter(x["action"] for x in all_sft)),
        },
    )
    print(f"[collect_sft_v3] Shard {args.shard_id} complete!", flush=True)


if __name__ == "__main__":
    main()
