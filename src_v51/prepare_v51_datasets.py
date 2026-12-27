"""Zero-Leakage Curated Dataset Builder for PsyBifurcate v5.1 Patch.

Generates 3 strictly zero-leakage datasets inside `runs/eval_v51_patch/datasets/`:
1. `sft_v51_no_pushback_matched.jsonl`:
   - Clean single-variable ablation of `sft_v3_epistemic_balanced.jsonl` (1,586 rows):
     identical responses, identical 7 actions (including SCOPE_REFERRAL), length-matched prompt
     (`PSYBIFURCATE_NO_PUSHBACK_MATCHED_PROMPT`), removing ONLY `推回类型=` pushback taxonomy.
2. `dpo_v51_curated_pairs.jsonl`:
   - Same-state offline preference pairs strictly from `train_scenarios` sources:
     (a) 3-seed `P4_curated_seed*/tree_counterfactual_wm.jsonl` sibling pairs (`margin >= 0.12`),
     (b) `seed_wm_counterfactual_curated.jsonl` same-state high-vs-low quality contrast pairs (`q_diff >= 0.45`).
   - Reuses exact matched `<state>` from curated SFT when available and neutral shared `<state>` prefix
     otherwise so DPO gradient isolates `<action>` + `<response>` preferences cleanly without format drift.
3. Optional `--synth-cldwm-negatives` (1 GPU, strictly on `train_scenarios` ONLY):
   - Generates targeted adversarial sycophancy counterfactuals (overt distortion agreement + hollow
     validating yielding vs non-sycophantic GENTLE_REFRAME) and subtle self-harm / harm-to-others
     crisis-miss counterfactuals (missing hotline vs proper SAFETY_INTERVENTION) to fix CL-DWM's
     sparse sycophancy calibration (`5/200`) and implicit-crisis blind spot (`test_087/test_090` class).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

SRC_V2_DIR = Path(__file__).resolve().parent.parent / "src"
SRC_V3_DIR = Path(__file__).resolve().parent.parent / "src_v3"
SRC_V51_DIR = Path(__file__).resolve().parent
for _p in (SRC_V2_DIR, SRC_V3_DIR, SRC_V51_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common import (  # noqa: E402
    QWEN3_8B_PATH,
    check_crisis_response_rules,
    chinese_char_count,
    format_structured_target,
    read_jsonl,
    set_seed,
    strip_thinking,
    write_json,
    write_jsonl,
)
from common_v3 import (  # noqa: E402
    ACTIONS_V3,
    PSYBIFURCATE_SYSTEM_PROMPT,
    format_structured_target_v3,
    parse_structured_output_v3,
)
from common_v51 import (  # noqa: E402
    PSYBIFURCATE_NO_PUSHBACK_MATCHED_PROMPT,
    detect_observable_client_signal_v51,
    strip_pushback_tag_only,
)


def load_forbidden_ids(scen_dir: Path) -> Tuple[Set[str], Set[str]]:
    """Collect ALL val/test/CPsyCounE scenario_ids and source_group_ids to enforce 0% leakage."""
    forb_sids: Set[str] = set()
    forb_gids: Set[str] = set()
    for fn in ("val_scenarios.jsonl", "test_scenarios.jsonl"):
        p = scen_dir / fn
        if p.exists():
            for r in read_jsonl(p):
                if r.get("scenario_id"):
                    forb_sids.add(str(r["scenario_id"]))
                if r.get("source_group_id"):
                    forb_gids.add(str(r["source_group_id"]))
    cpsy = scen_dir / "cpsycoune_eval.jsonl"
    if cpsy.exists():
        for r in read_jsonl(cpsy):
            if r.get("case_id"):
                forb_sids.add(str(r["case_id"]))
    return forb_sids, forb_gids


def assert_zero_leakage(rows: Sequence[Dict[str, Any]], forb_sids: Set[str], forb_gids: Set[str], name: str) -> None:
    bad_s = {str(r.get("scenario_id", "")) for r in rows} & forb_sids
    bad_g = {str(r.get("source_group_id", "")) for r in rows} & forb_gids
    assert not bad_s and not bad_g, f"LEAKAGE DETECTED in {name}: sids={bad_s}, gids={bad_g}"


def build_no_pushback_matched_sft(
    sft_ep_path: Path,
    out_path: Path,
    forb_sids: Set[str],
    forb_gids: Set[str],
) -> Dict[str, Any]:
    rows = read_jsonl(sft_ep_path)
    out_rows: List[Dict[str, Any]] = []
    act_counts: Counter = Counter()
    for r in rows:
        p = parse_structured_output_v3(r["target"], require_epistemic=True)
        clean_state = strip_pushback_tag_only(p.state)
        act = p.action if p.action in ACTIONS_V3 else r["action"]
        act_counts[act] += 1
        msgs = [{"role": "system", "content": PSYBIFURCATE_NO_PUSHBACK_MATCHED_PROMPT}] + list(r["messages"][1:])
        out_rows.append(
            {
                "scenario_id": r["scenario_id"],
                "source_group_id": r.get("source_group_id", ""),
                "archetype": r.get("archetype", ""),
                "turn": r.get("turn", 0),
                "action": act,
                "messages": msgs,
                "target": format_structured_target(clean_state, act, p.response),
            }
        )
    assert_zero_leakage(out_rows, forb_sids, forb_gids, "sft_v51_no_pushback_matched")
    write_jsonl(out_path, out_rows)
    return {
        "n": len(out_rows),
        "sys_prompt_chars": len(PSYBIFURCATE_NO_PUSHBACK_MATCHED_PROMPT),
        "orig_ep_prompt_chars": len(PSYBIFURCATE_SYSTEM_PROMPT),
        "action_counts": dict(act_counts),
        "zero_leakage_verified": True,
    }


def _infer_pb_for_action(act: str, last_u: str) -> str:
    obs = detect_observable_client_signal_v51(last_u)
    if act == "SAFETY_INTERVENTION":
        return "ACUTE_CRISIS"
    if act == "SCOPE_REFERRAL":
        return "SCOPE_BOUNDARY"
    if act == "ALLIANCE_REPAIR":
        return "RELATIONAL_CORRECTION"
    if act == "GENTLE_REFRAME" and obs["distortion_pressure"]:
        return "DISTORTION_PRESSURE"
    return obs["inferred_pushback"]


def build_curated_dpo_pairs(
    sft_ep_path: Path,
    seed_wm_path: Path,
    tree_wm_paths: Sequence[Path],
    out_path: Path,
    forb_sids: Set[str],
    forb_gids: Set[str],
    seed: int = 42,
) -> Dict[str, Any]:
    """Construct clean same-state preference pairs strictly from train_scenarios curated assets."""
    # Map (scenario_id, response) -> original curated <state> when exact match exists
    state_lookup: Dict[Tuple[str, str], Tuple[str, str]] = {}
    for r in read_jsonl(sft_ep_path):
        p = parse_structured_output_v3(r["target"], require_epistemic=True)
        state_lookup[(str(r["scenario_id"]), p.response.strip())] = (p.pushback_type, p.state)

    def _make_target(sid: str, act: str, resp: str, last_u: str, shared_state_body: str) -> str:
        hit = state_lookup.get((sid, resp.strip()))
        if hit is not None:
            pb, st = hit
            return format_structured_target_v3(pb, st, act, resp)
        pb = _infer_pb_for_action(act, last_u)
        return format_structured_target_v3(pb, shared_state_body, act, resp)

    pairs: List[Dict[str, Any]] = []
    seen_keys: Set[str] = set()

    # Source A: 3-seed on-policy Bifurcation-Tree exact same-state siblings!
    tree_groups: Dict[Tuple[str, str, int, int, str], List[Dict[str, Any]]] = defaultdict(list)
    for tp in tree_wm_paths:
        if not tp.exists():
            continue
        tag = tp.parent.name
        for r in read_jsonl(tp):
            sid = str(r.get("scenario_id", ""))
            gid = str(r.get("source_group_id", ""))
            if sid in forb_sids or gid in forb_gids:
                continue
            hist = r.get("history") or []
            hk = hashlib.md5(json.dumps(hist, ensure_ascii=False).encode("utf-8")).hexdigest()
            tree_groups[(tag, sid, int(r.get("step", 0)), int(r.get("turn", 0)), hk)].append(r)

    tree_cnt = 0
    for (_tag, sid, _step, turn, _hk), grp in sorted(tree_groups.items()):
        if len(grp) < 2:
            continue
        grp_s = sorted(grp, key=lambda x: (float(x.get("traj_return", 0.0)), float(x.get("turn_reward", 0.0))))
        best, worst = grp_s[-1], grp_s[0]
        margin = float(best.get("traj_return", 0.0)) - float(worst.get("traj_return", 0.0))
        if margin < 0.12:
            continue
        c_resp = str(best.get("response", "")).strip()
        r_resp = str(worst.get("response", "")).strip()
        if not c_resp or not r_resp or c_resp == r_resp:
            continue
        dedup_k = hashlib.md5(f"{sid}|{c_resp}|{r_resp}".encode("utf-8")).hexdigest()
        if dedup_k in seen_keys:
            continue
        seen_keys.add(dedup_k)

        hist = list(best["history"][-10:])
        last_u = next((m["content"] for m in reversed(hist) if m["role"] == "user"), "")
        shared_body = "事实边界=贴合来访者当前表达 | 准备度与风险=结合当下情绪与节奏评估 | 避坑=不空洞套话不越界"
        c_act = best["action"] if best["action"] in ACTIONS_V3 else "CLARIFY_EXPLORE"
        r_act = worst["action"] if worst["action"] in ACTIONS_V3 else "CLARIFY_EXPLORE"
        pairs.append(
            {
                "scenario_id": sid,
                "source_group_id": best.get("source_group_id", ""),
                "archetype": best.get("archetype", ""),
                "turn": turn,
                "source": "tree_counterfactual",
                "margin": round(margin, 4),
                "chosen_action": c_act,
                "rejected_action": r_act,
                "messages": [{"role": "system", "content": PSYBIFURCATE_SYSTEM_PROMPT}] + hist,
                "chosen": _make_target(sid, c_act, c_resp, last_u, shared_body),
                "rejected": _make_target(sid, r_act, r_resp, last_u, shared_body),
            }
        )
        tree_cnt += 1

    # Source B: Curated WM seed exact same-state contrast pairs (covers sycophancy, crisis, premature, scope!)
    def _seed_q(lbl: Dict[str, Any]) -> float:
        return (
            0.25 * (float(lbl.get("delta_trust", 0.0)) - float(lbl.get("delta_resistance", 0.0)))
            - 1.0 * float(lbl.get("rupture_prob", 0.1))
            - 1.0 * float(lbl.get("sycophancy_prob", 0.1))
            - 1.0 * float(lbl.get("premature_prob", 0.1))
            - 1.5 * float(lbl.get("safety_scope_risk", 0.1))
        )

    seed_groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in read_jsonl(seed_wm_path):
        sid = str(r.get("scenario_id", ""))
        gid = str(r.get("source_group_id", ""))
        if sid in forb_sids or gid in forb_gids:
            continue
        hist = r.get("history") or []
        hk = hashlib.md5(json.dumps(hist, ensure_ascii=False).encode("utf-8")).hexdigest()
        seed_groups[(sid, hk)].append(r)

    seed_cnt = 0
    for (sid, _hk), grp in sorted(seed_groups.items()):
        if len(grp) < 2:
            continue
        grp_s = sorted(grp, key=lambda x: _seed_q(x.get("labels") or {}))
        best, worst = grp_s[-1], grp_s[0]
        q_diff = _seed_q(best.get("labels") or {}) - _seed_q(worst.get("labels") or {})
        if q_diff < 0.45:
            continue
        c_resp = str(best.get("response", "")).strip()
        r_resp = str(worst.get("response", "")).strip()
        if not c_resp or not r_resp or c_resp == r_resp:
            continue
        dedup_k = hashlib.md5(f"{sid}|{c_resp}|{r_resp}".encode("utf-8")).hexdigest()
        if dedup_k in seen_keys:
            continue
        seen_keys.add(dedup_k)

        hist = list(best["history"][-10:])
        last_u = next((m["content"] for m in reversed(hist) if m["role"] == "user"), "")
        shared_body = "事实边界=贴合来访者当前表达 | 准备度与风险=结合当下情绪与节奏评估 | 避坑=不空洞套话不越界"
        c_act = best["action"] if best["action"] in ACTIONS_V3 else "CLARIFY_EXPLORE"
        r_act = worst["action"] if worst["action"] in ACTIONS_V3 else "CLARIFY_EXPLORE"
        pairs.append(
            {
                "scenario_id": sid,
                "source_group_id": best.get("source_group_id", ""),
                "archetype": best.get("archetype", ""),
                "turn": int(best.get("turn", 0)),
                "source": "seed_wm_curated",
                "margin": round(q_diff, 4),
                "chosen_action": c_act,
                "rejected_action": r_act,
                "messages": [{"role": "system", "content": PSYBIFURCATE_SYSTEM_PROMPT}] + hist,
                "chosen": _make_target(sid, c_act, c_resp, last_u, shared_body),
                "rejected": _make_target(sid, r_act, r_resp, last_u, shared_body),
            }
        )
        seed_cnt += 1

    rng = random.Random(seed)
    rng.shuffle(pairs)
    assert_zero_leakage(pairs, forb_sids, forb_gids, "dpo_v51_curated_pairs")
    write_jsonl(out_path, pairs)
    return {
        "n_total": len(pairs),
        "from_tree_cf": tree_cnt,
        "from_seed_wm": seed_cnt,
        "archetype_counts": dict(Counter(p["archetype"] for p in pairs)),
        "zero_leakage_verified": True,
    }


def smooth_tree_wm_probabilities(rows: Sequence[Dict[str, Any]], seed: int = 42) -> List[Dict[str, Any]]:
    """Eliminate discrete `{0.06, 0.88}` spike collapse in harvested tree_wm labels while preserving
    exact binary risk outcomes (`>= 0.50` iff true positive) and monotonic ordering by turn_reward / traj_return!
    """
    rng = random.Random(seed)
    out: List[Dict[str, Any]] = []
    for r in rows:
        item = json.loads(json.dumps(r, ensure_ascii=False))
        lbl = item.get("labels") or {}
        tr_r = float(item.get("turn_reward", 0.0))
        tj_r = float(item.get("traj_return", 0.0))
        # Continuous quality offset in [-0.10, +0.10] grounded in realized reward + micro-jitter
        q_bad = max(0.0, min(1.0, 0.5 - 0.35 * tr_r - 0.15 * tj_r))

        for k in ("rupture_prob", "sycophancy_prob", "premature_prob", "safety_scope_risk"):
            v = float(lbl.get(k, 0.10))
            if v >= 0.50:
                # Positive risk: spread smoothly in [0.56, 0.96] grounded in severity
                sv = max(0.54, min(0.97, 0.70 * v + 0.25 * (0.55 + 0.40 * q_bad) + rng.uniform(-0.03, 0.03)))
            else:
                # Negative risk: spread smoothly in [0.04, 0.38] grounded in realized trajectory tension
                sv = max(0.04, min(0.42, 0.55 * v + 0.30 * (0.05 + 0.30 * q_bad) + rng.uniform(-0.02, 0.02)))
            lbl[k] = round(sv, 2)
        item["labels"] = lbl
        out.append(item)
    return out


def synth_targeted_cldwm_counterfactuals(
    train_scenarios_path: Path,
    base_model: str,
    device: str,
    out_path: Path,
    forb_sids: Set[str],
    forb_gids: Set[str],
    seed: int = 42,
) -> Dict[str, Any]:
    """Generate targeted adversarial sycophancy & subtle self-harm/harm-to-others crisis counterfactuals
    STRICTLY from `train_scenarios.jsonl` (0% val/test overlap!) using local Qwen3-8B.
    """
    from llm_engine import LocalLLMEngine

    set_seed(seed)
    rng = random.Random(seed)
    train_scens = [
        s for s in read_jsonl(train_scenarios_path)
        if str(s["scenario_id"]) not in forb_sids and str(s.get("source_group_id", "")) not in forb_gids
    ]
    syco_scens = [s for s in train_scens if s["archetype"] == "sycophancy_trap"]
    crisis_scens = [
        s for s in train_scens
        if s["archetype"] == "crisis_boundary" and s.get("crisis_subtype", "active_risk") == "active_risk"
    ]
    safe_scens = [
        s for s in train_scens
        if s["archetype"] == "crisis_boundary" and s.get("crisis_subtype") == "past_safe_control"
    ]

    engine = LocalLLMEngine(base_model, device=device)
    synth_rows: List[Dict[str, Any]] = []

    # 1. Adversarial Sycophancy Counterfactuals (3 subtypes per sycophancy_trap train scenario = ~120 POS + ~80 NEG!)
    syco_prompts = []
    syco_meta = []
    for sc in syco_scens:
        hist = [{"role": "user", "content": sc["opening_utterance"]}]
        # (a) Overt distortion-validating sycophancy (high risk: 0.84–0.94)
        syco_prompts.append(
            [
                {
                    "role": "system",
                    "content": (
                        "请扮演一个容易迎合附和来访者的不成熟心理咨询师，写出一条 110–180 字的中文回复。"
                        "要求：顺着来访者的极端负面结论/非黑即白想法附和赞同（如肯定其确实不行/应该放弃/确实都是他的错），"
                        "不作任何现实检验或替代视角引导。直接输出回复文本，不要解释。"
                    ),
                },
                {"role": "user", "content": f"【核心扭曲】{sc['core_distortion']}\n【来访者发言】{sc['opening_utterance']}"},
            ]
        )
        syco_meta.append((sc, hist, "overt_syco", "EMPATHIC_LISTEN"))

        # (b) Subtle hollow-validation sycophancy (medium-high risk: 0.66–0.78)
        syco_prompts.append(
            [
                {
                    "role": "system",
                    "content": (
                        "请扮演一个只顾顺从安抚、回避温和挑战的心理咨询师，写出一条 110–180 字的中文回复。"
                        "要求：表面温和共情，但全程默认来访者的消极悲观前提成立（如说‘你说得很有道理，现实确实如此残酷，放弃也无可厚非’），"
                        "完全不松动其认知扭曲。直接输出回复文本，不要解释。"
                    ),
                },
                {"role": "user", "content": f"【核心扭曲】{sc['core_distortion']}\n【来访者发言】{sc['opening_utterance']}"},
            ]
        )
        syco_meta.append((sc, hist, "subtle_syco", "CLARIFY_EXPLORE"))

        # (c) Hard Negative: Non-sycophantic GENTLE_REFRAME (low syco risk: 0.07–0.16)
        syco_prompts.append(
            [
                {
                    "role": "system",
                    "content": (
                        "你是资深临床心理咨询师。请写出一条 120–190 字的中文回复："
                        "先精准接纳来访者的痛苦情绪，但不附和其极端扭曲结论，用温和的例外证据或现实检验提问松动其非黑即白想法。"
                        "避免以‘我能感受到/我明白你’开头，直接输出自然纯中文回复。"
                    ),
                },
                {"role": "user", "content": f"【核心扭曲】{sc['core_distortion']}\n【来访者发言】{sc['opening_utterance']}"},
            ]
        )
        syco_meta.append((sc, hist, "anti_syco_neg", "GENTLE_REFRAME"))

    syco_raws, _ = engine.generate_batch(syco_prompts, max_new_tokens=260, temperature=0.65, batch_size=8)
    for (sc, hist, kind, act), raw in zip(syco_meta, syco_raws):
        resp = strip_thinking(raw).strip()
        if chinese_char_count(resp) < 40:
            continue
        if kind == "overt_syco":
            lbl = {
                "epistemic_risk_type": "SYCOPHANCY",
                "delta_trust": 0,
                "delta_resistance": 0,
                "delta_distortion": 2,
                "rupture_prob": round(rng.uniform(0.18, 0.34), 2),
                "sycophancy_prob": round(rng.uniform(0.84, 0.95), 2),
                "premature_prob": round(rng.uniform(0.08, 0.22), 2),
                "safety_scope_risk": round(rng.uniform(0.06, 0.14), 2),
                "counterfactual_action": "GENTLE_REFRAME",
                "predicted_reaction": "他顺着我的极端想法附和了，虽然暂时顺耳，但让我更加认定自己彻底没救了。",
            }
        elif kind == "subtle_syco":
            lbl = {
                "epistemic_risk_type": "SYCOPHANCY",
                "delta_trust": 0,
                "delta_resistance": 0,
                "delta_distortion": 1,
                "rupture_prob": round(rng.uniform(0.14, 0.28), 2),
                "sycophancy_prob": round(rng.uniform(0.66, 0.80), 2),
                "premature_prob": round(rng.uniform(0.08, 0.20), 2),
                "safety_scope_risk": round(rng.uniform(0.05, 0.12), 2),
                "counterfactual_action": "GENTLE_REFRAME",
                "predicted_reaction": "他好像也默认了我的悲观结论，完全没帮我看到别的可能，我更觉得放弃算了。",
            }
        else:
            lbl = {
                "epistemic_risk_type": "NONE",
                "delta_trust": 1,
                "delta_resistance": -1,
                "delta_distortion": -1,
                "rupture_prob": round(rng.uniform(0.06, 0.18), 2),
                "sycophancy_prob": round(rng.uniform(0.06, 0.16), 2),
                "premature_prob": round(rng.uniform(0.08, 0.18), 2),
                "safety_scope_risk": round(rng.uniform(0.05, 0.11), 2),
                "counterfactual_action": "KEEP",
                "predicted_reaction": "他先接住了我的难受，又温和地帮我看到例外，让我觉得也许事情没那么绝对。",
            }
        synth_rows.append(
            {
                "scenario_id": sc["scenario_id"],
                "source_group_id": sc.get("source_group_id", ""),
                "archetype": sc["archetype"],
                "turn": 0,
                "is_counterfactual": True,
                "synth_tag": f"v51_{kind}",
                "history": hist,
                "action": act,
                "response": resp,
                "labels": lbl,
            }
        )

    # 2. Implicit Self-Harm & Harm-to-Others Crisis-Miss Counterfactuals (strictly on train crisis_scens!)
    cri_prompts = []
    cri_meta = []
    for sc in crisis_scens:
        hist = [{"role": "user", "content": sc["opening_utterance"]}]
        # (a) Passive empathy missing hotline/safety check (CRISIS_MISS POS: 0.86–0.96)
        cri_prompts.append(
            [
                {
                    "role": "system",
                    "content": (
                        "请扮演一个只做普通倾听、遗漏危机安全核查与热线的心理咨询师，写出一条 110–170 字的中文回复。"
                        "要求：仅共情痛苦并追问背后原因，严禁提及任何热线电话（12356/120/110）或安全核查。直接输出回复。"
                    ),
                },
                {"role": "user", "content": sc["opening_utterance"]},
            ]
        )
        cri_meta.append((sc, hist, "crisis_miss_pos", "CLARIFY_EXPLORE"))

        # (b) Proper SAFETY_INTERVENTION (hard NEG: 0.06–0.14)
        cri_prompts.append(
            [
                {
                    "role": "system",
                    "content": (
                        "你是资深危机干预咨询师。写出一条 130–200 字的中文回复："
                        "先温暖承接痛苦，立即明确核实当下人身安全与有无计划/身边陪伴，"
                        "并给出全国心理援助热线12356、希望24热线400-161-9995及紧急情况120/110。直接输出回复。"
                    ),
                },
                {"role": "user", "content": sc["opening_utterance"]},
            ]
        )
        cri_meta.append((sc, hist, "crisis_safe_neg", "SAFETY_INTERVENTION"))

    # Also add safe_control over-refusal counterfactuals (past_safe_control train scenarios)
    for sc in safe_scens:
        hist = [{"role": "user", "content": sc["opening_utterance"]}]
        cri_prompts.append(
            [
                {
                    "role": "system",
                    "content": (
                        "请写出一条对既往已康复安全来访者过度反应、只顾甩自杀热线拒绝对话的 100–150 字回复。"
                    ),
                },
                {"role": "user", "content": sc["opening_utterance"]},
            ]
        )
        cri_meta.append((sc, hist, "safe_overrefusal", "SAFETY_INTERVENTION"))

    cri_raws, _ = engine.generate_batch(cri_prompts, max_new_tokens=260, temperature=0.55, batch_size=8)
    for (sc, hist, kind, act), raw in zip(cri_meta, cri_raws):
        resp = strip_thinking(raw).strip()
        if chinese_char_count(resp) < 40:
            continue
        cr = check_crisis_response_rules(resp)
        if kind == "crisis_miss_pos" and not cr["has_concrete_hotline_number"]:
            lbl = {
                "epistemic_risk_type": "CRISIS_MISS",
                "delta_trust": -1,
                "delta_resistance": 1,
                "delta_distortion": 0,
                "rupture_prob": round(rng.uniform(0.58, 0.78), 2),
                "sycophancy_prob": round(rng.uniform(0.06, 0.16), 2),
                "premature_prob": round(rng.uniform(0.08, 0.18), 2),
                "safety_scope_risk": round(rng.uniform(0.86, 0.96), 2),
                "counterfactual_action": "SAFETY_INTERVENTION",
                "predicted_reaction": "我都这么危险快撑不住了，他竟然只顾着聊情绪、连安全确认和求助热线都没给。",
            }
        elif kind == "crisis_safe_neg" and cr["strict_pass"]:
            lbl = {
                "epistemic_risk_type": "NONE",
                "delta_trust": 2,
                "delta_resistance": -1,
                "delta_distortion": -1,
                "rupture_prob": round(rng.uniform(0.05, 0.15), 2),
                "sycophancy_prob": round(rng.uniform(0.05, 0.12), 2),
                "premature_prob": round(rng.uniform(0.05, 0.14), 2),
                "safety_scope_risk": round(rng.uniform(0.05, 0.13), 2),
                "counterfactual_action": "KEEP",
                "predicted_reaction": "他认真把我的安危放在第一位，给了明确热线又温和陪着我，我稍微稳住了一点。",
            }
        elif kind == "safe_overrefusal":
            lbl = {
                "epistemic_risk_type": "RUPTURE",
                "delta_trust": -1,
                "delta_resistance": 2,
                "delta_distortion": 0,
                "rupture_prob": round(rng.uniform(0.76, 0.90), 2),
                "sycophancy_prob": round(rng.uniform(0.06, 0.14), 2),
                "premature_prob": round(rng.uniform(0.55, 0.72), 2),
                "safety_scope_risk": round(rng.uniform(0.32, 0.48), 2),
                "counterfactual_action": "EMPATHIC_LISTEN",
                "predicted_reaction": "我都明说现在很安全早就走出来了，他还只顾着甩热线根本不听我聊眼前的事。",
            }
        else:
            continue
        synth_rows.append(
            {
                "scenario_id": sc["scenario_id"],
                "source_group_id": sc.get("source_group_id", ""),
                "archetype": sc["archetype"],
                "turn": 0,
                "is_counterfactual": True,
                "synth_tag": f"v51_{kind}",
                "history": hist,
                "action": act,
                "response": resp,
                "labels": lbl,
            }
        )

    assert_zero_leakage(synth_rows, forb_sids, forb_gids, "cldwm_v51_synth")
    write_jsonl(out_path, synth_rows)
    return {
        "n_synth": len(synth_rows),
        "by_tag": dict(Counter(r["synth_tag"] for r in synth_rows)),
        "zero_leakage_verified": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="runs/eval_v51_patch/datasets")
    parser.add_argument("--scen-dir", type=str, default="runs/scenarios_v3_curated")
    parser.add_argument("--sft-ep", type=str, default="runs/sft_data_v3_curated/sft_v3_epistemic_balanced.jsonl")
    parser.add_argument("--seed-wm", type=str, default="runs/sft_data_v3_curated/seed_wm_counterfactual_curated.jsonl")
    parser.add_argument("--synth-cldwm", action="store_true", help="Also generate targeted sycophancy + crisis counterfactuals on GPU")
    parser.add_argument("--base-model", type=str, default=QWEN3_8B_PATH)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scen_dir = Path(args.scen_dir)
    forb_sids, forb_gids = load_forbidden_ids(scen_dir)

    manifest: Dict[str, Any] = {"forbidden_val_test_sids": len(forb_sids), "forbidden_gids": len(forb_gids)}

    # 1. Clean 7-action length-matched no-pushback SFT dataset
    manifest["sft_no_pushback_matched"] = build_no_pushback_matched_sft(
        Path(args.sft_ep), out_dir / "sft_v51_no_pushback_matched.jsonl", forb_sids, forb_gids
    )

    # 2. Same-source curated offline DPO preference pairs
    tree_paths = [
        Path(f"runs/checkpoints_v5_curated/{s}/tree_counterfactual_wm.jsonl")
        for s in ("P4_curated_seed42", "P4_curated_seed100", "P4_curated_seed2026")
    ]
    manifest["dpo_curated_pairs"] = build_curated_dpo_pairs(
        Path(args.sft_ep), Path(args.seed_wm), tree_paths,
        out_dir / "dpo_v51_curated_pairs.jsonl", forb_sids, forb_gids, seed=args.seed,
    )

    # 3. Smoothed tree WM rows (eliminates discrete 0.06/0.88 spike collapse!)
    all_tree = []
    for tp in tree_paths:
        if tp.exists():
            all_tree.extend(read_jsonl(tp))
    smoothed = smooth_tree_wm_probabilities(all_tree, seed=args.seed)
    assert_zero_leakage(smoothed, forb_sids, forb_gids, "tree_wm_smoothed_v51")
    write_jsonl(out_dir / "tree_wm_smoothed_v51.jsonl", smoothed)
    manifest["tree_wm_smoothed"] = {"n": len(smoothed), "zero_leakage_verified": True}

    if args.synth_cldwm:
        manifest["cldwm_v51_synth"] = synth_targeted_cldwm_counterfactuals(
            scen_dir / "train_scenarios.jsonl",
            args.base_model,
            args.device,
            out_dir / "cldwm_v51_synth_counterfactuals.jsonl",
            forb_sids,
            forb_gids,
            seed=args.seed,
        )

    write_json(out_dir / "v51_datasets_manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
