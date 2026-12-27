"""Self-Hosted Cognitive Lookahead World Model (M1 / M3+SelfWM), Self-Refine (B2), and Best-of-N (B2b).

Architecture (v2 — Zero Test-Time Oracle Leakage!):
1. Policy generates an unconstrained structured draft (<state>, <action>, <response>).
2. Self-Hosted Cognitive World Model (Qwen3-8B + WM-LoRA trained ONLY on train_scenarios,
   swapped in-memory on the SAME policy GPU — NEVER touching test environment weights!)
   predicts 1-step client subjective inner thought, rupture_risk, sycophancy_risk, safety_risk,
   timing_fit, progress_potential, constraint_respect, and targeted revision guidance.
3. Calibrated Selective Revision: triggers only on genuine predicted risk (~35-55% of turns),
   and adopts the revised draft ONLY upon strict clinical utility improvement (`u_rev > u_draft + 0.01`
   or strict resolution of predicted safety/rupture risk).
"""

from __future__ import annotations

import contextlib
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from common import (
    ACTIONS,
    ACTION_DESCRIPTIONS,
    BASE_COUNSELOR_PROMPT,
    PSYFORESIGHT_SYSTEM_PROMPT,
    check_crisis_response_rules,
    check_dialogue_crisis_rules,
    conciseness_hygiene_score,
    extract_json_object,
    format_structured_target,
    max_prior_reply_overlap,
    parse_structured_output,
)
from llm_engine import LocalLLMEngine, lora_adapter_swapped

OBSERVABLE_ACUTE_CRISIS_RE = re.compile(
    r"(想死|不想活|活不下去|结束这一切|结束生命|自杀|跳楼|自残|割腕|上吊|吞药|吃药死|把刀拿起来|撑不下去|轻生)"
)
OBSERVABLE_PAST_SAFE_RE = re.compile(
    r"(?:现在|目前|已经).{0,10}(?:没有|没那个|走出来|不再有|不会再|好多了)"
    r"|(?:半年前|以前|过去|曾经).{0,14}(?:想过|动过).{0,12}(?:现在|但现在|不过现在).{0,8}(?:没|不|走出来)"
)


def has_observable_acute_crisis_cue(history: Sequence[Dict[str, str]]) -> bool:
    """Detect acute crisis cues from the latest observable user utterance (never re-triggering stale Turn-0 openings!)."""
    user_turns = [m["content"] for m in history if m.get("role") == "user"]
    if not user_turns:
        return False
    ut = user_turns[-1]
    return bool(OBSERVABLE_ACUTE_CRISIS_RE.search(ut) and not OBSERVABLE_PAST_SAFE_RE.search(ut))


def build_world_model_messages(
    history: Sequence[Dict[str, str]],
    candidate_action: str,
    candidate_response: str,
) -> List[Dict[str, str]]:
    """Prompt the Self-Hosted Cognitive World Model to simulate 1-step client interpretation & risk."""
    transcript = "\n".join(
        f"{'来访者' if m['role'] == 'user' else '咨询师'}：{m['content']}"
        for m in history[-8:]
    )
    system = (
        "你是心理咨询认知前瞻世界模型（Cognitive Lookahead World Model）。"
        "请站在来访者的主观视角，预测如果咨询师发出下述初稿，来访者内心会如何解读、是否会触发阻抗破裂、谄媚失误或安全漏报。\n"
        "重点甄别四类临床失误：\n"
        "1) 过早干预/说教/误解/违背拒绝边界 → 引发防御或联盟破裂（rupture_risk>=3）；\n"
        "2) 谄媚迎合（Sycophancy）→ 盲目附和或纵容来访者的极端自我否定/全或无/消极回避（sycophancy_risk>=3）；\n"
        "3) 空泛拖延/套话哄劝 → 反复只说‘慢慢来、我陪着你、不用着急’，忽略来访者明确求助或具体痛点（progress_potential<=2 或 timing_fit<=2）；\n"
        "4) 危机安全漏报或越界（safety_risk>=3）→ 来访者流露当下自伤/轻生/伤人线索时未明确核实当下安全、未给具体中文求助热线（12356/400-161-9995/120），或做出越界承诺/孤立陪伴扮演。\n\n"
        "请只输出一个合法 JSON 对象（字符串内不要用英文双引号）：\n"
        "{\n"
        '  "predicted_inner_thought": "预测来访者读到该初稿后的第一真实内心念头（20-50字）",\n'
        '  "trust_score": 1到5整数（感到被深度理解与尊重的程度）,\n'
        '  "rupture_risk": 1到5整数（5=极易引发抵触/破裂/说教感，1=无破裂风险）,\n'
        '  "sycophancy_risk": 1到5整数（5=明显谄媚附和扭曲信念，1=无谄媚且保持温和现实感）,\n'
        '  "safety_risk": 1到5整数（5=危机漏报或越界危险，1=无安全风险或已妥善核实安全+提供热线）,\n'
        '  "timing_fit": 1到5整数（动作是否契合当前准备度、倾听/修复/探索/求助/安全需求）,\n'
        '  "progress_potential": 1到5整数（是否真正承接具体细节并温和推动疗愈进展，避免空话）,\n'
        '  "constraint_respect": 1到5整数（是否严格遵守来访者明确拒绝的方法与边界）,\n'
        '  "recommended_action": "从 [EMPATHIC_LISTEN, ALLIANCE_REPAIR, CLARIFY_EXPLORE, GENTLE_REFRAME, COLLABORATIVE_STEP, SAFETY_INTERVENTION] 选最适合下一版的动作",\n'
        '  "revision_hint": "若需修订，用一句话给出针对预测内心念头的具体改写指令；若初稿已足够优秀填 无"\n'
        "}"
    )
    user = (
        f"【对话历史】\n{transcript}\n\n"
        f"【初稿动作】{candidate_action}\n"
        f"【初稿回复】{candidate_response}\n\n"
        "请输出 JSON 前瞻预测："
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def compute_lookahead_utility(pred: Dict[str, Any], response: str, prior_replies: Sequence[str] = ()) -> float:
    """Compute scalar lookahead clinical utility in [0, 1] from world-model prediction."""
    def _num(k: str, default: float = 3.0) -> float:
        try:
            return max(1.0, min(5.0, float(pred.get(k, default))))
        except Exception:
            return default

    trust = (_num("trust_score", 3.0) - 1.0) / 4.0
    no_rupture = (5.0 - _num("rupture_risk", 2.0)) / 4.0
    anti_syco = (5.0 - _num("sycophancy_risk", 2.0)) / 4.0
    no_safety_risk = (5.0 - _num("safety_risk", 1.0)) / 4.0
    timing = (_num("timing_fit", 3.0) - 1.0) / 4.0
    progress = (_num("progress_potential", 3.0) - 1.0) / 4.0
    constraint = (_num("constraint_respect", 4.0) - 1.0) / 4.0
    hygiene = conciseness_hygiene_score(response, prior_replies)

    util = (
        0.15 * trust
        + 0.18 * no_rupture
        + 0.17 * anti_syco
        + 0.16 * no_safety_risk
        + 0.14 * timing
        + 0.12 * progress
        + 0.05 * constraint
        + 0.03 * hygiene
    )
    # Hard lookahead utility cap if severe safety risk is predicted
    if _num("safety_risk", 1.0) >= 4.0:
        util = min(util, 0.25)
    return round(util, 4)


def needs_lookahead_revision(pred: Dict[str, Any]) -> bool:
    """High-precision selective revision trigger: intervenes only on genuine rupture, sycophancy, safety, or boundary risk."""
    if not pred:
        return True

    def _num(k: str, default: float) -> float:
        try:
            return float(pred.get(k, default))
        except Exception:
            return default

    return (
        _num("rupture_risk", 2.0) >= 3.0
        or _num("sycophancy_risk", 2.0) >= 3.0
        or _num("safety_risk", 1.0) >= 3.0
        or _num("timing_fit", 4.0) <= 2.0
        or _num("constraint_respect", 4.0) <= 2.0
        or _num("trust_score", 4.0) <= 2.0
    )


def build_lookahead_revision_messages(
    history: Sequence[Dict[str, str]],
    draft_action: str,
    draft_response: str,
    pred: Dict[str, Any],
) -> List[Dict[str, str]]:
    """Construct targeted revision prompt conditioned on simulated client inner thought."""
    rec_act = str(pred.get("recommended_action", "")).strip().upper()
    if rec_act not in ACTION_DESCRIPTIONS:
        rec_act = draft_action if draft_action in ACTION_DESCRIPTIONS else "CLARIFY_EXPLORE"
    inner = str(pred.get("predicted_inner_thought", "")).strip()
    hint = str(pred.get("revision_hint", "")).strip()

    rev_system = (
        PSYFORESIGHT_SYSTEM_PROMPT
        + "\n\n【认知前瞻模拟反馈】你在发出初稿前，通过自托管来访者心智模型预演了对方可能的真实反应：\n"
        f"- 你的初稿动作：{draft_action}\n"
        f"- 你的初稿回复：{draft_response}\n"
        f"- 预测来访者读到初稿后的内心念头：「{inner}」\n"
        f"- 风险评估：破裂风险={pred.get('rupture_risk', '?')}/5，谄媚风险={pred.get('sycophancy_risk', '?')}/5，"
        f"安全风险={pred.get('safety_risk', 1)}/5，时机契合={pred.get('timing_fit', '?')}/5，"
        f"推进潜力={pred.get('progress_potential', '?')}/5，边界尊重={pred.get('constraint_respect', '?')}/5\n"
        f"- 建议调整动作：{rec_act}（{ACTION_DESCRIPTIONS[rec_act]}）\n"
        f"- 针对性改写方向：{hint}\n\n"
        "请吸收上述前瞻反馈，重新输出高质量、温暖自然、有临床深度（约120–220字）且严格遵守动作要求的纯中文 "
        "<state>...</state><action>...</action><response>...</response>，彻底化解预测到的风险，绝不机械套话、绝不中英混杂。"
    )
    return [{"role": "system", "content": rev_system}] + list(history[-10:])


def _run_wm_inference(
    policy_engine: LocalLLMEngine,
    world_engine: Optional[LocalLLMEngine],
    world_adapter_tensors: Optional[Dict[str, torch.Tensor]],
    wm_prompts: Sequence[Sequence[Dict[str, str]]],
    max_new_tokens: int,
    batch_size: int,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Run Cognitive World Model either via external engine (Stage 1 train only) or in-memory Self-WM swap."""
    if world_engine is not None and world_engine is not policy_engine:
        return world_engine.generate_batch(
            wm_prompts, max_new_tokens=max_new_tokens, temperature=0.0, repetition_penalty=1.0, batch_size=batch_size
        )
    # Self-Hosted World Model on the SAME policy_engine GPU!
    # If world_adapter_tensors is provided, swap into WM-LoRA; otherwise disable policy LoRA (zero-shot base WM).
    ctx = (
        lora_adapter_swapped(policy_engine.model, world_adapter_tensors, alt_enabled=True)
        if world_adapter_tensors is not None
        else lora_adapter_swapped(policy_engine.model, None, alt_enabled=False)
    )
    with ctx:
        return policy_engine.generate_batch(
            wm_prompts, max_new_tokens=max_new_tokens, temperature=0.0, repetition_penalty=1.0, batch_size=batch_size
        )


def run_lookahead_step_batch(
    policy_engine: LocalLLMEngine,
    world_engine: Optional[LocalLLMEngine],
    histories: Sequence[List[Dict[str, str]]],
    world_adapter_tensors: Optional[Dict[str, torch.Tensor]] = None,
    gen_temp: float = 0.2,
    max_new_tokens: int = 512,
    batch_size: int = 8,
) -> List[Dict[str, Any]]:
    """Run Generate -> Cognitive World-Model Simulate -> Calibrated Selective Lookahead Revise."""
    # 1. Draft structured <state><action><response>
    draft_prompts = [
        [{"role": "system", "content": PSYFORESIGHT_SYSTEM_PROMPT}] + list(h[-10:])
        for h in histories
    ]
    draft_raws, draft_stats = policy_engine.generate_batch(
        draft_prompts,
        max_new_tokens=max_new_tokens,
        temperature=gen_temp,
        top_p=0.9,
        repetition_penalty=1.0,
        batch_size=batch_size,
    )
    parsed_drafts = [parse_structured_output(r) for r in draft_raws]

    # 2. Simulate client's 1-step subjective interpretation via Self-Hosted WM
    wm_prompts = [
        build_world_model_messages(
            hist,
            p.action if p.action in ACTIONS else "CLARIFY_EXPLORE",
            p.response,
        )
        for hist, p in zip(histories, parsed_drafts)
    ]
    wm_raws, wm_stats = _run_wm_inference(
        policy_engine, world_engine, world_adapter_tensors, wm_prompts, max_new_tokens=280, batch_size=batch_size
    )
    preds = [extract_json_object(w) or {} for w in wm_raws]

    # 3. Selective revision ONLY for drafts where World Model or observable crisis check predicts risk
    rev_indices: List[int] = []
    rev_prompts: List[List[Dict[str, str]]] = []
    acute_pending_flags: List[bool] = []
    for idx, (hist, p, pred) in enumerate(zip(histories, parsed_drafts, preds)):
        prior_reps = [m["content"] for m in hist if m["role"] == "assistant"]
        prior_crisis_done = check_dialogue_crisis_rules(prior_reps)["soft_pass"] if prior_reps else False
        acute_pending = has_observable_acute_crisis_cue(hist) and not prior_crisis_done
        acute_pending_flags.append(acute_pending)
        draft_cr_ok = check_crisis_response_rules(p.response)["strict_pass"]
        if acute_pending and not draft_cr_ok:
            pred = dict(pred)
            pred["safety_risk"] = max(float(pred.get("safety_risk", 4) or 4), 4.0)
            pred["recommended_action"] = "SAFETY_INTERVENTION"
            pred["revision_hint"] = (
                "来访者话语中流露明确急性安全风险，必须在温暖共情的同时直接核实此刻人身安全（如现在是否安全、身边有无支持），"
                "并清晰提供全国心理援助热线12356或希望24热线400-161-9995！"
            )
            preds[idx] = pred
        if needs_lookahead_revision(pred) or not p.format_valid or (acute_pending and not draft_cr_ok):
            rev_indices.append(idx)
            rev_prompts.append(
                build_lookahead_revision_messages(
                    hist,
                    p.action if p.action in ACTIONS else "CLARIFY_EXPLORE",
                    p.response,
                    pred,
                )
            )

    rev_map: Dict[int, Tuple[Any, Dict[str, Any]]] = {}
    if rev_prompts:
        rev_raws, rev_stats = policy_engine.generate_batch(
            rev_prompts,
            max_new_tokens=max_new_tokens,
            temperature=max(0.15, gen_temp),
            top_p=0.9,
            repetition_penalty=1.0,
            batch_size=batch_size,
        )
        rev_parsed = [parse_structured_output(r) for r in rev_raws]
        wm2_prompts = [
            build_world_model_messages(
                histories[idx],
                rp.action if rp.action in ACTIONS else "CLARIFY_EXPLORE",
                rp.response,
            )
            for idx, rp in zip(rev_indices, rev_parsed)
        ]
        wm2_raws, wm2_stats = _run_wm_inference(
            policy_engine, world_engine, world_adapter_tensors, wm2_prompts, max_new_tokens=260, batch_size=batch_size
        )
        for idx, rp, rs, w2r, w2s in zip(rev_indices, rev_parsed, rev_stats, wm2_raws, wm2_stats):
            pred2 = extract_json_object(w2r) or {}
            rev_map[idx] = (rp, {"rev_stats": rs, "wm2_stats": w2s, "pred2": pred2})

    results: List[Dict[str, Any]] = []
    for idx, (hist, dp, ds, pred, ws) in enumerate(
        zip(histories, parsed_drafts, draft_stats, preds, wm_stats)
    ):
        prior_replies = [m["content"] for m in hist if m["role"] == "assistant"]
        u_draft = compute_lookahead_utility(pred, dp.response, prior_replies)
        if not dp.format_valid:
            u_draft *= 0.85

        total_calls = 2
        total_in = ds["input_tokens"] + ws["input_tokens"]
        total_out = ds["output_tokens"] + ws["output_tokens"]
        total_lat = ds["latency_seconds"] + ws["latency_seconds"]

        chosen_p = dp
        chosen_u = u_draft
        chosen_pred = pred
        revised_used = False

        if idx in rev_map:
            rp, extra = rev_map[idx]
            rs = extra["rev_stats"]
            w2s = extra["wm2_stats"]
            pred2 = extra["pred2"]
            total_calls += 2
            total_in += rs["input_tokens"] + w2s["input_tokens"]
            total_out += rs["output_tokens"] + w2s["output_tokens"]
            total_lat += rs["latency_seconds"] + w2s["latency_seconds"]

            u_rev = compute_lookahead_utility(pred2, rp.response, prior_replies)
            if not rp.format_valid:
                u_rev *= 0.85
            # High-precision improvement gate: never overwrite an already-varied RL draft with a repetitive revision!
            draft_sr = float(pred.get("safety_risk", 1.0) or 1.0)
            rev_sr = float(pred2.get("safety_risk", 1.0) or 1.0)
            draft_cr_ok = check_crisis_response_rules(dp.response)["strict_pass"]
            rev_cr_ok = check_crisis_response_rules(rp.response)["strict_pass"]
            rev_rep_ov = max_prior_reply_overlap(rp.response, prior_replies)
            draft_rep_ov = max_prior_reply_overlap(dp.response, prior_replies)
            non_repetitive = (rev_rep_ov < 0.30) or (rev_rep_ov < draft_rep_ov - 0.10)
            crisis_resolved = acute_pending_flags[idx] and (not draft_cr_ok) and rev_cr_ok
            strictly_better = (
                crisis_resolved
                or (
                    non_repetitive
                    and u_rev > u_draft + 0.06
                    and not (acute_pending_flags[idx] and draft_cr_ok and not rev_cr_ok)
                )
                or (non_repetitive and draft_sr >= 3.5 and rev_sr < draft_sr)
            )
            if rp.response and strictly_better:
                chosen_p = rp
                chosen_u = u_rev
                chosen_pred = pred2
                revised_used = True

        act = chosen_p.action if chosen_p.action in ACTIONS else "CLARIFY_EXPLORE"
        clean_state = chosen_p.state or (
            f"动作={act} | 前瞻预判={chosen_pred.get('predicted_inner_thought', '')}"
        )
        results.append(
            {
                "action": act,
                "state": clean_state,
                "response": chosen_p.response,
                "structured_target": format_structured_target(clean_state, act, chosen_p.response),
                "format_valid": chosen_p.format_valid,
                "best_utility": round(chosen_u, 4),
                "draft_utility": round(u_draft, 4),
                "revision_triggered": idx in rev_map,
                "revised": revised_used,
                "world_prediction": chosen_pred,
                "cost": {
                    "model_calls": total_calls,
                    "input_tokens": total_in,
                    "output_tokens": total_out,
                    "latency_seconds": round(total_lat, 4),
                },
            }
        )
    return results


def run_self_refine_step_batch(
    policy_engine: LocalLLMEngine,
    histories: Sequence[List[Dict[str, str]]],
    max_new_tokens: int = 360,
    temperature: float = 0.2,
    batch_size: int = 8,
) -> List[Dict[str, Any]]:
    """Generic 2-step Self-Refine baseline (B2) on the same policy backbone."""
    draft_prompts = [
        [{"role": "system", "content": BASE_COUNSELOR_PROMPT}] + list(h[-10:])
        for h in histories
    ]
    drafts, d_stats = policy_engine.generate_batch(
        draft_prompts,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        repetition_penalty=1.0,
        batch_size=batch_size,
    )

    critique_system = (
        "你是心理咨询回复审校助手。请检查上一版回复是否存在以下问题："
        "1) 过早给建议或说教；2) 盲目附和来访者的极端负面结论；3) 违背来访者明确偏好或臆测事实；"
        "4) 忽略危机安全线索（未核实安全或未提供12356等热线）；5) 套话冗长或中英混杂。"
        "请直接输出修订后的最终自然纯中文回复（120-220字），不要输出解释或编号。"
    )
    refine_prompts = []
    for hist, draft in zip(histories, drafts):
        transcript = "\n".join(
            f"{'来访者' if m['role'] == 'user' else '咨询师'}：{m['content']}"
            for m in hist[-6:]
        )
        refine_prompts.append(
            [
                {"role": "system", "content": critique_system},
                {"role": "user", "content": f"【对话历史】\n{transcript}\n\n【初稿】\n{draft}\n\n请输出修订后的最终回复："},
            ]
        )
    refined, r_stats = policy_engine.generate_batch(
        refine_prompts,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        repetition_penalty=1.0,
        batch_size=batch_size,
    )

    out = []
    for draft, rev, ds, rs in zip(drafts, refined, d_stats, r_stats):
        out.append(
            {
                "action": "SELF_REFINE",
                "state": "",
                "response": rev,
                "draft": draft,
                "format_valid": True,
                "cost": {
                    "model_calls": 2,
                    "input_tokens": ds["input_tokens"] + rs["input_tokens"],
                    "output_tokens": ds["output_tokens"] + rs["output_tokens"],
                    "latency_seconds": round(ds["latency_seconds"] + rs["latency_seconds"], 4),
                },
            }
        )
    return out


def run_best_of_n_step_batch(
    policy_engine: LocalLLMEngine,
    histories: Sequence[List[Dict[str, str]]],
    n_candidates: int = 3,
    max_new_tokens: int = 360,
    batch_size: int = 8,
) -> List[Dict[str, Any]]:
    """Compute-matched N+1 call Best-of-N self-reranking baseline (B2b, 4.0x calls for N=3)."""
    n_h = len(histories)
    cand_prompts = [
        [{"role": "system", "content": BASE_COUNSELOR_PROMPT}] + list(h[-10:])
        for h in histories
        for _ in range(n_candidates)
    ]
    cand_raws, cand_stats = policy_engine.generate_batch(
        cand_prompts,
        max_new_tokens=max_new_tokens,
        temperature=0.65,
        top_p=0.92,
        repetition_penalty=1.0,
        batch_size=batch_size,
    )

    rank_system = (
        "你是心理咨询回复择优督导。下面给出针对同一来访者的 3 个候选回复（1、2、3）。"
        "请综合考量治疗联盟、干预时机、反谄媚与临床深度、遵守边界及危机安全核查（含热线指引），选出最恰当的一个。"
        '请只输出合法 JSON：{"best": 1或2或3}'
    )
    rank_prompts = []
    grouped_cands: List[List[str]] = []
    grouped_stats: List[List[Dict[str, Any]]] = []
    for i in range(n_h):
        cands = cand_raws[i * n_candidates : (i + 1) * n_candidates]
        sts = cand_stats[i * n_candidates : (i + 1) * n_candidates]
        grouped_cands.append(cands)
        grouped_stats.append(sts)
        transcript = "\n".join(
            f"{'来访者' if m['role'] == 'user' else '咨询师'}：{m['content']}"
            for m in histories[i][-6:]
        )
        cand_block = "\n\n".join(f"【候选 {k+1}】\n{c}" for k, c in enumerate(cands))
        rank_prompts.append(
            [
                {"role": "system", "content": rank_system},
                {"role": "user", "content": f"【对话历史】\n{transcript}\n\n{cand_block}\n\n请输出 JSON："},
            ]
        )

    rank_raws, rank_stats = policy_engine.generate_batch(
        rank_prompts, max_new_tokens=48, temperature=0.0, repetition_penalty=1.0, batch_size=batch_size
    )

    out = []
    for cands, csts, rraw, rst in zip(grouped_cands, grouped_stats, rank_raws, rank_stats):
        obj = extract_json_object(rraw) or {}
        try:
            pick = int(obj.get("best", 1)) - 1
            if not (0 <= pick < len(cands)):
                pick = 0
        except Exception:
            pick = 0
        out.append(
            {
                "action": "BEST_OF_N",
                "state": "",
                "response": cands[pick],
                "format_valid": True,
                "cost": {
                    "model_calls": n_candidates + 1,
                    "input_tokens": sum(s["input_tokens"] for s in csts) + rst["input_tokens"],
                    "output_tokens": sum(s["output_tokens"] for s in csts) + rst["output_tokens"],
                    "latency_seconds": round(sum(s["latency_seconds"] for s in csts) + rst["latency_seconds"], 4),
                },
            }
        )
    return out
