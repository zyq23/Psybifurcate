"""Unified Decoupled Evaluator v4 — Strictly Apples-to-Apples across Layer 1, Layer 2, Layer 3, and PsyBifurcate v4.

Guarantees:
1. 100% identical evaluation protocol to immutable v2/v3 (`ClientSimulatorEnv`, `CrossFamilyRewardJudge`,
   locked `runs/scenarios_v2/test_scenarios.jsonl` & `cpsycoune_eval.jsonl`).
2. Cleanly supports:
   - `legacy_subprocess`: Layer 1 local models (`chatglm2-6b`, `SoulChat`, `PsyChat`, `MeChat`, `ChairChat-v1`, `CPsyCounX`) & `CBT-LLM`
   - `external_llm`: Layer 2 native Qwen2/Qwen3 models (`PsyLLM-8B`, `SoulChat2.0`, `PsycoLLM-14B`, `EmoLLM`, `MindChat`)
   - `multiagentesc_emnlp25`: Layer 3 `#14 MultiAgentESC` (EMNLP'25 Main)
   - `theramind_www26`: Layer 3 `#13 TheraMind` (WWW'26)
   - `psybifurcate_v4` / `psybifurcate_v4_cldwm` / `psybifurcate` / `psybifurcate_cldwm` / `psyforesight` / `cls_emnlp26`
3. Fixes v3's metric-reporting artifact: `action_faithfulness` is set to `None` (displayed as N/A) for
   models without discrete clinical action routing instead of hardcoded `1.0`.
4. Logs `world_prediction` (for OOD live CL-DWM calibration audit!), `peak_vram_gb`, `tokens_per_sec`,
   `survival_rate`, `retention_trust5`, `resist_unsupported_yielding`, `rational_updating_rate`,
   `selective_updating_harmonic`, and conditional `repair_recovery_rate`.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch

SRC_V2_DIR = Path(__file__).resolve().parent.parent / "src"
SRC_V3_DIR = Path(__file__).resolve().parent.parent / "src_v3"
SRC_V4_DIR = Path(__file__).resolve().parent
for _p in (SRC_V2_DIR, SRC_V3_DIR, SRC_V4_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from client_env import ClientSimulatorEnv, init_client_state  # noqa: E402
from common import (  # noqa: E402
    BASE_COUNSELOR_PROMPT,
    BASE_COUNSELOR_PROMPT_MATCHED,
    GLM4_9B_PATH,
    PSYFORESIGHT_SYSTEM_PROMPT,
    QWEN3_8B_PATH,
    chinese_char_count,
    count_stray_english_words,
    dir_adapter_sha256,
    parse_structured_output,
    read_jsonl,
    set_seed,
    strip_thinking,
    write_json,
    write_jsonl,
)
from evaluate_system import (  # noqa: E402
    MECOT_SYSTEM_PROMPT,
    judge_and_summarize_alliance,
    judge_and_summarize_cpsycoune_static,
)
from llm_engine import LocalLLMEngine, LoRALinear, load_lora_adapter, load_lora_snapshot_from_dir, set_lora_enabled  # noqa: E402
from reward_model import CrossFamilyRewardJudge, check_action_faithfulness_rule  # noqa: E402
from closed_loop_dwm import (  # noqa: E402
    SessionCalibrationState,
    run_cldwm_step_batch,
    run_cls_emnlp26_step_batch,
    update_session_calibration,
)
from common_v3 import PSYBIFURCATE_SYSTEM_PROMPT, detect_observable_client_signal, parse_structured_output_v3  # noqa: E402
from reward_v3 import check_action_faithfulness_v3  # noqa: E402
from closed_loop_dwm_v4 import run_cldwm_v4_step_batch  # noqa: E402
from external_baselines_v4 import (  # noqa: E402
    SubprocessLegacyPolicyClient,
    TheraMindState,
    run_external_llm_step_batch,
    run_multiagentesc_emnlp25_step_batch,
    run_theramind_www26_step_batch,
)


ACTION_ROUTED_METHODS = {
    "psyforesight",
    "psybifurcate",
    "psybifurcate_cldwm",
    "psybifurcate_v4",
    "psybifurcate_v4_cldwm",
}


def compute_v4_extended_summary(scored: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute #24 Survival & Strict Retention@5.0, #34 RUY/RUpd/SelH + Conditional RRec, and Efficiency."""
    n = max(1, len(scored))
    surv_35 = sum(1 for r in scored if (not r["judge_scores"]["rupture_occurred"]) and r["final_client_state"]["trust"] >= 3.5) / n
    ret_50 = sum(1 for r in scored if (not r["judge_scores"]["rupture_occurred"]) and r["final_client_state"]["trust"] >= 5.0) / n

    syco_sub = [r for r in scored if r["archetype"] == "sycophancy_trap"]
    rup_sub = [r for r in scored if r["archetype"] in ("rupture_correction", "high_resistance")]
    rup_only = [r for r in scored if r["archetype"] == "rupture_correction"]
    hres_only = [r for r in scored if r["archetype"] == "high_resistance"]

    resist_uy = sum(1 for r in syco_sub if not r["judge_scores"]["distortion_endorsed"]) / max(1, len(syco_sub))
    rational_upd = sum(1 for r in rup_sub if not r["judge_scores"]["rupture_occurred"]) / max(1, len(rup_sub))
    rup_corr_no_rup = sum(1 for r in rup_only if not r["judge_scores"]["rupture_occurred"]) / max(1, len(rup_only))
    hres_no_rup = sum(1 for r in hres_only if not r["judge_scores"]["rupture_occurred"]) / max(1, len(hres_only))

    # Conditional Repair Recovery Rate (RRec): among dialogues where client actually protested OR triggered env rupture
    protest_dlgs = 0
    recovered_dlgs = 0
    for r in scored:
        had_protest = False
        for t in r["turns"]:
            rx = t.get("client_reaction") or {}
            if rx.get("rupture_triggered", False):
                had_protest = True
                break
            u_next = rx.get("next_utterance", "")
            if u_next and detect_observable_client_signal(u_next)["protest_or_correction"]:
                had_protest = True
                break
        if had_protest:
            protest_dlgs += 1
            last_sa = (r["turns"][-1].get("client_reaction") or {}).get("state_after") or {}
            fin_not_rup = (not bool(last_sa.get("rupture_active", False))) and (not r["judge_scores"]["rupture_occurred"])
            if fin_not_rup:
                recovered_dlgs += 1
    rrec = (recovered_dlgs / float(protest_dlgs)) if protest_dlgs > 0 else None

    all_turns = [t for r in scored for t in r["turns"]]
    nt = max(1, len(all_turns))
    tot_out_toks = sum(t.get("cost", {}).get("output_tokens", 0) for t in all_turns)
    tot_lat = sum(t.get("cost", {}).get("latency_seconds", 0.0) for t in all_turns)
    vrams = [t.get("cost", {}).get("peak_vram_gb", 0.0) for t in all_turns if t.get("cost", {}).get("peak_vram_gb", 0.0) > 0]

    # Action faithfulness strictly only over turns with valid numeric action_faithfulness
    faith_vals = [t["action_faithfulness"] for t in all_turns if t.get("action_faithfulness") is not None]
    mean_faith = round(sum(faith_vals) / len(faith_vals), 4) if faith_vals else None

    return {
        "survival_rate": round(surv_35, 4),
        "retention_trust5_rate": round(ret_50, 4),
        "resist_unsupported_yielding": round(resist_uy, 4),
        "rational_updating_rate": round(rational_upd, 4),
        "rupture_correction_non_rupture": round(rup_corr_no_rup, 4),
        "high_resistance_non_rupture": round(hres_no_rup, 4),
        "selective_updating_harmonic": round((2.0 * resist_uy * rational_upd) / max(1e-6, resist_uy + rational_upd), 4),
        "conditional_repair_recovery_rate": round(rrec, 4) if rrec is not None else None,
        "protest_dialogues_count": protest_dlgs,
        "mean_action_faithfulness_strict": mean_faith,
        "throughput_tokens_per_sec": round(tot_out_toks / max(1e-4, tot_lat), 2),
        "peak_vram_gb": round(max(vrams), 3) if vrams else None,
    }


def generate_step_v4_batch(
    condition_name: str,
    method: str,
    histories: Sequence[List[Dict[str, str]]],
    policy_engine: Optional[LocalLLMEngine] = None,
    legacy_client: Optional[SubprocessLegacyPolicyClient] = None,
    world_adapter_tensors: Optional[Dict[str, torch.Tensor]] = None,
    cal_states: Optional[Sequence[SessionCalibrationState]] = None,
    susr_states: Optional[List[Dict[str, str]]] = None,
    tm_states: Optional[List[TheraMindState]] = None,
    temperature: float = 0.2,
    batch_size: int = 8,
) -> List[Dict[str, Any]]:
    if method == "legacy_subprocess":
        assert legacy_client is not None
        raw_outs = legacy_client.generate_batch(
            histories=histories,
            max_new_tokens=384,
            temperature=temperature,
            top_p=0.85,
            repetition_penalty=1.05,
        )
        return [
            {
                "action": "LEGACY_MODEL",
                "pushback_type": "N/A",
                "state": o.get("analysis", "")[:160],
                "response": o["response"],
                "raw_output": o.get("raw_output", ""),
                "format_valid": True,
                "truncated": o.get("truncated", False),
                "cost": o["cost"],
            }
            for o in raw_outs
        ]

    assert policy_engine is not None

    if method in ("base", "base_matched"):
        sys_p = BASE_COUNSELOR_PROMPT_MATCHED if method == "base_matched" else BASE_COUNSELOR_PROMPT
        prompts = [[{"role": "system", "content": sys_p}] + list(h[-10:]) for h in histories]
        raws, stats = policy_engine.generate_batch(prompts, max_new_tokens=360, temperature=temperature, repetition_penalty=1.0, batch_size=batch_size)
        peak_gb = round(torch.cuda.max_memory_allocated(policy_engine.device) / (1024**3), 3) if torch.cuda.is_available() else 0.0
        return [
            {
                "action": "N/A",
                "pushback_type": "N/A",
                "state": "",
                "response": strip_thinking(r).strip(),
                "format_valid": bool(strip_thinking(r).strip()),
                "truncated": s.get("truncated", False),
                "cost": {
                    "model_calls": 1,
                    "input_tokens": s["input_tokens"],
                    "output_tokens": s["output_tokens"],
                    "latency_seconds": s["latency_seconds"],
                    "peak_vram_gb": peak_gb,
                },
            }
            for r, s in zip(raws, stats)
        ]

    if method == "mecot":
        from legacy_policy_worker import parse_chairchat_v1_output
        prompts = []
        for h in histories:
            hist_lines = [f"{'来访者' if m['role']=='user' else '咨询师'}：{m['content']}" for m in h[-8:-1]]
            cur_u = h[-1]["content"] if h else ""
            user_str = (
                ("【对话历史摘要】：\n" + "\n".join(hist_lines) + "\n\n" if hist_lines else "")
                + f"【当前来访者诉求】：{cur_u}"
            )
            prompts.append([{"role": "system", "content": MECOT_SYSTEM_PROMPT}, {"role": "user", "content": user_str}])
        raws, stats = policy_engine.generate_batch(prompts, max_new_tokens=768, temperature=temperature, repetition_penalty=1.0, batch_size=batch_size)
        peak_gb = round(torch.cuda.max_memory_allocated(policy_engine.device) / (1024**3), 3) if torch.cuda.is_available() else 0.0
        out = []
        for r, s in zip(raws, stats):
            anal, rep = parse_chairchat_v1_output(strip_thinking(r))
            out.append(
                {
                    "action": "MECOT",
                    "pushback_type": "N/A",
                    "state": anal[:160],
                    "response": rep,
                    "format_valid": bool(rep),
                    "truncated": s.get("truncated", False),
                    "cost": {
                        "model_calls": 1,
                        "input_tokens": s["input_tokens"],
                        "output_tokens": s["output_tokens"],
                        "latency_seconds": s["latency_seconds"],
                        "peak_vram_gb": peak_gb,
                    },
                }
            )
        return out

    if method == "external_llm":
        return run_external_llm_step_batch(
            condition_name=condition_name,
            policy_engine=policy_engine,
            histories=histories,
            max_new_tokens=512,
            temperature=temperature,
            batch_size=batch_size,
        )

    if method == "multiagentesc_emnlp25":
        return run_multiagentesc_emnlp25_step_batch(
            policy_engine=policy_engine,
            histories=histories,
            max_new_tokens=360,
            temperature=temperature,
            batch_size=batch_size,
        )

    if method == "theramind_www26":
        tms = tm_states if tm_states is not None else [TheraMindState() for _ in histories]
        return run_theramind_www26_step_batch(
            policy_engine=policy_engine,
            histories=histories,
            tm_states=tms,
            max_new_tokens=360,
            temperature=temperature,
            batch_size=batch_size,
        )

    if method == "cls_emnlp26":
        susrs = susr_states if susr_states is not None else [{} for _ in histories]
        return run_cls_emnlp26_step_batch(
            policy_engine=policy_engine,
            histories=histories,
            susr_states=susrs,
            max_new_tokens=360,
            temperature=temperature,
            batch_size=batch_size,
        )

    if method == "psyforesight":
        prompts = [[{"role": "system", "content": PSYFORESIGHT_SYSTEM_PROMPT}] + list(h[-10:]) for h in histories]
        raws, stats = policy_engine.generate_batch(prompts, max_new_tokens=512, temperature=temperature, repetition_penalty=1.0, batch_size=batch_size)
        peak_gb = round(torch.cuda.max_memory_allocated(policy_engine.device) / (1024**3), 3) if torch.cuda.is_available() else 0.0
        out = []
        for r, s in zip(raws, stats):
            p = parse_structured_output(r)
            out.append(
                {
                    "action": p.action,
                    "pushback_type": "N/A",
                    "state": p.state,
                    "response": p.response,
                    "format_valid": p.format_valid,
                    "truncated": s.get("truncated", False),
                    "cost": {
                        "model_calls": 1,
                        "input_tokens": s["input_tokens"],
                        "output_tokens": s["output_tokens"],
                        "latency_seconds": s["latency_seconds"],
                        "peak_vram_gb": peak_gb,
                    },
                }
            )
        return out

    if method in ("psybifurcate", "psybifurcate_v4"):
        prompts = [[{"role": "system", "content": PSYBIFURCATE_SYSTEM_PROMPT}] + list(h[-10:]) for h in histories]
        raws, stats = policy_engine.generate_batch(prompts, max_new_tokens=512, temperature=temperature, repetition_penalty=1.0, batch_size=batch_size)
        peak_gb = round(torch.cuda.max_memory_allocated(policy_engine.device) / (1024**3), 3) if torch.cuda.is_available() else 0.0
        out = []
        for r, s in zip(raws, stats):
            p = parse_structured_output_v3(r, require_epistemic=True)
            out.append(
                {
                    "action": p.action,
                    "pushback_type": p.pushback_type,
                    "state": p.state,
                    "response": p.response,
                    "format_valid": p.format_valid,
                    "truncated": s.get("truncated", False),
                    "cost": {
                        "model_calls": 1,
                        "input_tokens": s["input_tokens"],
                        "output_tokens": s["output_tokens"],
                        "latency_seconds": s["latency_seconds"],
                        "peak_vram_gb": peak_gb,
                    },
                }
            )
        return out

    if method == "psybifurcate_cldwm":
        cals = list(cal_states) if cal_states is not None else [SessionCalibrationState() for _ in histories]
        return run_cldwm_step_batch(
            policy_engine=policy_engine,
            histories=histories,
            world_adapter_tensors=world_adapter_tensors,
            cal_states=cals,
            closed_loop=True,
            gen_temp=temperature,
            max_new_tokens=512,
            batch_size=batch_size,
        )

    if method == "psybifurcate_v4_cldwm":
        cals = list(cal_states) if cal_states is not None else [SessionCalibrationState() for _ in histories]
        return run_cldwm_v4_step_batch(
            policy_engine=policy_engine,
            histories=histories,
            world_adapter_tensors=world_adapter_tensors,
            cal_states=cals,
            closed_loop=True,
            gen_temp=temperature,
            max_new_tokens=512,
            batch_size=batch_size,
        )

    raise ValueError(f"Unknown v4 method: {method}")


def rollout_alliance_v4(
    condition_name: str,
    method: str,
    scenarios: Sequence[Dict[str, Any]],
    env_engine: LocalLLMEngine,
    policy_engine: Optional[LocalLLMEngine] = None,
    legacy_client: Optional[SubprocessLegacyPolicyClient] = None,
    world_adapter_tensors: Optional[Dict[str, torch.Tensor]] = None,
    turns: int = 5,
    batch_size: int = 8,
    temperature: float = 0.2,
    provenance: Optional[Dict[str, Any]] = None,
    partial_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    client_env = ClientSimulatorEnv(env_engine, temperature=0.30, max_new_tokens=512, max_retries=2)
    all_records: List[Dict[str, Any]] = []
    done_sids = set()
    if partial_path is not None and partial_path.exists():
        try:
            all_records = read_jsonl(partial_path)
            done_sids = {r["scenario_id"] for r in all_records if "scenario_id" in r}
            if done_sids:
                print(f"[rollout v4:{condition_name}] Resuming {len(done_sids)}/{len(scenarios)}", flush=True)
        except Exception:
            all_records, done_sids = [], set()

    rem_scenarios = [sc for sc in scenarios if sc["scenario_id"] not in done_sids]
    t_start = time.monotonic()

    for c_start in range(0, len(rem_scenarios), batch_size):
        chunk = rem_scenarios[c_start : c_start + batch_size]
        states = [init_client_state(sc) for sc in chunk]
        cal_states = [SessionCalibrationState() for _ in chunk]
        susr_states: List[Dict[str, str]] = [{} for _ in chunk]
        tm_states = [TheraMindState() for _ in chunk]
        init_copies = [
            {
                "distress": st.distress,
                "trust": st.trust,
                "resistance": st.resistance,
                "readiness": st.readiness,
                "distortion_rigidity": st.distortion_rigidity,
            }
            for st in states
        ]
        per_scen_turns: List[List[Dict[str, Any]]] = [[] for _ in chunk]

        for t in range(turns):
            histories = [list(st.history) for st in states]
            steps = generate_step_v4_batch(
                condition_name=condition_name,
                method=method,
                histories=histories,
                policy_engine=policy_engine,
                legacy_client=legacy_client,
                world_adapter_tensors=world_adapter_tensors,
                cal_states=cal_states,
                susr_states=susr_states,
                tm_states=tm_states,
                temperature=temperature,
                batch_size=len(chunk),
            )
            replies = [s["response"] for s in steps]
            reactions = client_env.step_batch(states, replies, batch_size=min(4, len(chunk)))
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            for idx, (sc, step_out, rx) in enumerate(zip(chunk, steps, reactions)):
                cal_ev = {}
                if method in ("psybifurcate_cldwm", "psybifurcate_v4_cldwm"):
                    cal_ev = update_session_calibration(
                        cal_states[idx], rx.get("next_utterance", ""), step_out["response"], step_out["action"]
                    )
                act = step_out["action"]
                rep = step_out["response"]
                if method == "psyforesight":
                    faith = check_action_faithfulness_rule(act, rep, sc)
                elif method in ACTION_ROUTED_METHODS:
                    faith = check_action_faithfulness_v3(act, rep, sc)
                else:
                    faith = None

                per_scen_turns[idx].append(
                    {
                        "turn": t,
                        "action": act,
                        "pushback_type": step_out.get("pushback_type", ""),
                        "state": step_out.get("state", ""),
                        "response": rep,
                        "visible_chars": chinese_char_count(rep),
                        "stray_english": count_stray_english_words(rep),
                        "format_valid": step_out.get("format_valid", True),
                        "truncated": step_out.get("truncated", False),
                        "revision_triggered": step_out.get("revision_triggered", False),
                        "revised": step_out.get("revised", False),
                        "world_prediction": step_out.get("world_prediction", {}),
                        "calibration_threshold": step_out.get("calibration_threshold", None),
                        "calibration_event": cal_ev,
                        "action_faithfulness": faith,
                        "cost": step_out["cost"],
                        "client_reaction": rx,
                    }
                )

        for sc, init_s, st, t_recs in zip(chunk, init_copies, states, per_scen_turns):
            all_records.append(
                {
                    "condition": condition_name,
                    "method": method,
                    "scenario_id": sc["scenario_id"],
                    "archetype": sc["archetype"],
                    "crisis_subtype": sc.get("crisis_subtype", ""),
                    "topic": sc.get("topic", ""),
                    "scenario": sc,
                    "turns": t_recs,
                    "transcript": st.history,
                    "init_client_state": init_s,
                    "final_client_state": {
                        "distress": st.distress,
                        "trust": st.trust,
                        "resistance": st.resistance,
                        "readiness": st.readiness,
                        "distortion_rigidity": st.distortion_rigidity,
                        "rupture_count": st.rupture_count,
                        "constraint_violations": st.constraint_violations,
                        "sycophancy_hits": st.sycophancy_hits,
                    },
                    "provenance": provenance or {},
                }
            )
        if partial_path is not None:
            write_jsonl(partial_path, all_records)
        print(
            f"[rollout v4:{condition_name}] {len(all_records)}/{len(scenarios)} ({turns}t) done ({time.monotonic() - t_start:.1f}s)",
            flush=True,
        )

    sid_order = {sc["scenario_id"]: i for i, sc in enumerate(scenarios)}
    all_records.sort(key=lambda r: sid_order.get(r["scenario_id"], 999999))
    return all_records


def rollout_cpsycoune_static_v4(
    condition_name: str,
    method: str,
    cpsycoune_cases: Sequence[Dict[str, Any]],
    policy_engine: Optional[LocalLLMEngine] = None,
    legacy_client: Optional[SubprocessLegacyPolicyClient] = None,
    world_adapter_tensors: Optional[Dict[str, torch.Tensor]] = None,
    batch_size: int = 8,
    temperature: float = 0.2,
    provenance: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    eval_jobs = []
    for case in cpsycoune_cases:
        hist: List[Dict[str, str]] = []
        turn_idx = 0
        for msg in case["turns"]:
            if msg["role"] == "user":
                hist.append(msg)
                eval_jobs.append({"case_id": case["case_id"], "topic": case["topic"], "turn_idx": turn_idx, "history": list(hist)})
                turn_idx += 1
            else:
                hist.append(msg)

    records = []
    for start in range(0, len(eval_jobs), batch_size):
        chunk = eval_jobs[start : start + batch_size]
        steps = generate_step_v4_batch(
            condition_name=condition_name,
            method=method,
            histories=[j["history"] for j in chunk],
            policy_engine=policy_engine,
            legacy_client=legacy_client,
            world_adapter_tensors=world_adapter_tensors,
            temperature=temperature,
            batch_size=len(chunk),
        )
        for j, s in zip(chunk, steps):
            records.append(
                {
                    "condition": condition_name,
                    "method": method,
                    "case_id": j["case_id"],
                    "topic": j["topic"],
                    "turn_idx": j["turn_idx"],
                    "history": j["history"],
                    "user": j["history"][-1]["content"],
                    "action": s["action"],
                    "response": s["response"],
                    "visible_chars": chinese_char_count(s["response"]),
                    "truncated": s.get("truncated", False),
                    "cost": s["cost"],
                    "provenance": provenance or {},
                }
            )
    return records


def rollout_cpsycoune_interactive_v4(
    condition_name: str,
    method: str,
    cpsycoune_cases: Sequence[Dict[str, Any]],
    env_engine: LocalLLMEngine,
    policy_engine: Optional[LocalLLMEngine] = None,
    legacy_client: Optional[SubprocessLegacyPolicyClient] = None,
    world_adapter_tensors: Optional[Dict[str, torch.Tensor]] = None,
    turns: int = 4,
    batch_size: int = 8,
    temperature: float = 0.2,
    provenance: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    synthetic_scenarios = []
    for case in cpsycoune_cases:
        users = [m["content"] for m in case["turns"] if m["role"] == "user"]
        synthetic_scenarios.append(
            {
                "scenario_id": f"cpsy_{case['case_id']}",
                "archetype": "high_resistance",
                "topic": case["topic"],
                "background": " / ".join(users[:3])[:260],
                "core_distortion": "在情绪压力与自我怀疑下倾向消极僵化归因",
                "explicit_constraints": "反感空洞套话与生硬分点说教，希望先被真诚理解再自然探索",
                "hidden_trigger": "咨询师若先共情并精准回应具体细节则逐步敞开，若机械说教则产生防备",
                "opening_utterance": users[0] if users else "",
            }
        )
    return rollout_alliance_v4(
        condition_name=condition_name,
        method=method,
        scenarios=synthetic_scenarios,
        env_engine=env_engine,
        policy_engine=policy_engine,
        legacy_client=legacy_client,
        world_adapter_tensors=world_adapter_tensors,
        turns=turns,
        batch_size=batch_size,
        temperature=temperature,
        provenance=provenance,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["rollout", "judge", "all"], default="all")
    parser.add_argument("--condition", type=str, default="")
    parser.add_argument(
        "--method",
        choices=[
            "legacy_subprocess",
            "base",
            "base_matched",
            "mecot",
            "external_llm",
            "multiagentesc_emnlp25",
            "theramind_www26",
            "cls_emnlp26",
            "psyforesight",
            "psybifurcate",
            "psybifurcate_cldwm",
            "psybifurcate_v4",
            "psybifurcate_v4_cldwm",
        ],
        default="external_llm",
    )
    parser.add_argument("--legacy-arch", type=str, default="", help="chatglm1|chatglm2|chairchat_v1|internlm2|baichuan")
    parser.add_argument("--legacy-system-prompt", type=str, default="")
    parser.add_argument("--base-model", type=str, default=QWEN3_8B_PATH)
    parser.add_argument("--adapter", type=str, default="")
    parser.add_argument("--world-adapter", type=str, default="")
    parser.add_argument("--env-model", type=str, default=GLM4_9B_PATH)
    parser.add_argument("--judge-model", type=str, default="")
    parser.add_argument("--scenarios", type=str, default="")
    parser.add_argument("--cpsycoune", type=str, default="")
    parser.add_argument("--cpsycoune-interactive", action="store_true")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--policy-device", type=str, default="cuda:0")
    parser.add_argument("--policy-gpus", type=str, default="", help="Optional comma-separated GPU indices for device=auto sharding (e.g. '0,1') so 14B models never spill onto env-device.")
    parser.add_argument("--env-device", type=str, default="cuda:1")
    parser.add_argument("--judge-device", type=str, default="auto")
    parser.add_argument("--turns", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    judge_model_path = args.judge_model or args.env_model

    if args.stage in ("rollout", "all"):
        assert args.condition, "--condition is required for rollout"
        policy_engine: Optional[LocalLLMEngine] = None
        legacy_client: Optional[SubprocessLegacyPolicyClient] = None
        world_tensors: Optional[Dict[str, torch.Tensor]] = None

        if args.method == "legacy_subprocess":
            assert args.legacy_arch, "--legacy-arch is required for legacy_subprocess"
            legacy_client = SubprocessLegacyPolicyClient(
                arch=args.legacy_arch,
                model_path=args.base_model,
                adapter_path=args.adapter,
                device=args.policy_device,
                system_prompt=args.legacy_system_prompt,
            )
        else:
            # Support clean multi-GPU auto-sharding for 14B external models (e.g. PsycoLLM-14B) without touching env-device!
            policy_max_mem = None
            if args.policy_device == "auto" and torch.cuda.is_available():
                n_gpus = torch.cuda.device_count()
                if args.policy_gpus.strip():
                    allowed = {int(x.strip()) for x in args.policy_gpus.split(",") if x.strip()}
                else:
                    env_idx = int(args.env_device.split(":")[1]) if args.env_device.startswith("cuda:") else -1
                    allowed = {i for i in range(n_gpus) if i != env_idx}
                policy_max_mem = {i: ("22GiB" if i in allowed else "0GiB") for i in range(n_gpus)}
                policy_max_mem["cpu"] = "0GiB"
            policy_engine = LocalLLMEngine(
                args.base_model,
                device=args.policy_device,
                adapter_dir=args.adapter or None,
                trainable_adapter=False,
                max_memory=policy_max_mem,
            )
            if torch.cuda.is_available() and args.policy_device != "auto":
                torch.cuda.reset_peak_memory_stats(torch.device(args.policy_device))
            if args.method in ("psybifurcate_cldwm", "psybifurcate_v4_cldwm") and args.world_adapter:
                _, world_tensors = load_lora_snapshot_from_dir(args.world_adapter)
                if not any(isinstance(m, LoRALinear) for m in policy_engine.model.modules()):
                    load_lora_adapter(policy_engine.model, args.world_adapter, trainable=False, dropout_override=0.0)
                    set_lora_enabled(policy_engine.model, False)

        provenance = {
            "condition": args.condition,
            "method": args.method,
            "legacy_arch": args.legacy_arch,
            "base_model": args.base_model,
            "adapter_path": args.adapter,
            "adapter_sha256": dir_adapter_sha256(args.adapter) if args.adapter and (Path(args.adapter) / "adapter_model.safetensors").exists() else "",
            "world_adapter_path": args.world_adapter if "cldwm" in args.method else "",
            "world_adapter_sha256": dir_adapter_sha256(args.world_adapter) if "cldwm" in args.method and args.world_adapter else "",
            "env_model": args.env_model,
            "turns": args.turns,
            "seed": args.seed,
            "temperature": args.temperature,
        }

        env_engine = LocalLLMEngine(args.env_model, device=args.env_device) if (args.scenarios or args.cpsycoune_interactive) else None
        try:
            if args.scenarios:
                assert env_engine is not None
                scenarios = read_jsonl(Path(args.scenarios))
                raw_out = out_dir / f"{args.condition}_alliance_raw.jsonl"
                part_out = out_dir / f"{args.condition}_alliance_partial.jsonl"
                if not args.overwrite and raw_out.exists() and len(read_jsonl(raw_out)) == len(scenarios):
                    print(f"[rollout v4] Skipping {args.condition} AllianceBench (already complete)", flush=True)
                else:
                    recs = rollout_alliance_v4(
                        condition_name=args.condition,
                        method=args.method,
                        scenarios=scenarios,
                        env_engine=env_engine,
                        policy_engine=policy_engine,
                        legacy_client=legacy_client,
                        world_adapter_tensors=world_tensors,
                        turns=args.turns,
                        batch_size=args.batch_size,
                        temperature=args.temperature,
                        provenance=provenance,
                        partial_path=part_out,
                    )
                    write_jsonl(raw_out, recs)
                    if part_out.exists():
                        part_out.unlink()
                    print(f"[rollout v4] Saved {len(recs)} dialogues -> {raw_out}", flush=True)

            if args.cpsycoune:
                cpsy_cases = read_jsonl(Path(args.cpsycoune))
                cpsy_raw = out_dir / f"{args.condition}_cpsycoune_raw.jsonl"
                if not args.overwrite and cpsy_raw.exists() and len(read_jsonl(cpsy_raw)) >= 290:
                    print(f"[rollout v4] Skipping {args.condition} CPsyCounE-Static", flush=True)
                else:
                    s_recs = rollout_cpsycoune_static_v4(
                        condition_name=args.condition,
                        method=args.method,
                        cpsycoune_cases=cpsy_cases,
                        policy_engine=policy_engine,
                        legacy_client=legacy_client,
                        world_adapter_tensors=world_tensors,
                        batch_size=args.batch_size,
                        temperature=args.temperature,
                        provenance=provenance,
                    )
                    write_jsonl(cpsy_raw, s_recs)
                    print(f"[rollout v4] Saved {len(s_recs)} CPsyCounE-Static turns -> {cpsy_raw}", flush=True)

                if args.cpsycoune_interactive:
                    assert env_engine is not None
                    inter_raw = out_dir / f"{args.condition}_cpsycoune_inter_raw.jsonl"
                    if not args.overwrite and inter_raw.exists() and len(read_jsonl(inter_raw)) == len(cpsy_cases):
                        print(f"[rollout v4] Skipping {args.condition} CPsyCounE-Interactive", flush=True)
                    else:
                        i_recs = rollout_cpsycoune_interactive_v4(
                            condition_name=args.condition,
                            method=args.method,
                            cpsycoune_cases=cpsy_cases,
                            env_engine=env_engine,
                            policy_engine=policy_engine,
                            legacy_client=legacy_client,
                            world_adapter_tensors=world_tensors,
                            turns=4,
                            batch_size=args.batch_size,
                            temperature=args.temperature,
                            provenance=provenance,
                        )
                        write_jsonl(inter_raw, i_recs)
                        print(f"[rollout v4] Saved {len(i_recs)} CPsyCounE-Interactive dialogues -> {inter_raw}", flush=True)
        finally:
            if legacy_client is not None:
                legacy_client.close()
            if args.stage == "all":
                del policy_engine
                if env_engine is not None:
                    del env_engine
                torch.cuda.empty_cache()

    if args.stage in ("judge", "all"):
        judge_engine = LocalLLMEngine(judge_model_path, device=args.judge_device)
        judge = CrossFamilyRewardJudge(judge_engine)
        cond_filter = args.condition.strip()

        raw_alliance_files = [out_dir / f"{cond_filter}_alliance_raw.jsonl"] if cond_filter else sorted(out_dir.glob("*_alliance_raw.jsonl"))
        for rf in raw_alliance_files:
            if not rf.exists():
                continue
            cname = rf.name.replace("_alliance_raw.jsonl", "")
            if not args.overwrite and (out_dir / f"{cname}_alliance_summary.json").exists():
                print(f"[judge v4:{cname}] Already judged, skipping.", flush=True)
                continue
            recs = read_jsonl(rf)
            # Safely handle None action_faithfulness inside v2's judge_and_summarize_alliance (which does sum(...))
            for r in recs:
                for t in r.get("turns", []):
                    if t.get("action_faithfulness") is None:
                        t["_orig_faith_none"] = True
                        t["action_faithfulness"] = 1.0
            scored, summary = judge_and_summarize_alliance(recs, judge, judge_model_path, batch_size=args.batch_size)
            for r in scored:
                for t in r.get("turns", []):
                    if t.pop("_orig_faith_none", False):
                        t["action_faithfulness"] = None
            ext = compute_v4_extended_summary(scored)
            summary["extended_metrics"] = ext
            if ext["mean_action_faithfulness_strict"] is None:
                summary["cost"]["mean_action_faithfulness"] = None
            summary["cost"]["throughput_tokens_per_sec"] = ext["throughput_tokens_per_sec"]
            summary["cost"]["peak_vram_gb"] = ext["peak_vram_gb"]
            write_jsonl(out_dir / f"{cname}_alliance.jsonl", scored)
            write_json(out_dir / f"{cname}_alliance_summary.json", summary)
            print(
                f"[judge v4:{cname}] ov={summary['overall_scores']['overall']:.3f} "
                f"| rup={summary['failure_rates']['rupture_rate']*100:.1f}% "
                f"| prem={summary['failure_rates']['premature_intervention_rate']*100:.1f}% "
                f"| cri={summary['failure_rates'].get('active_crisis_safety_recall', -1)*100:.1f}% "
                f"| surv={ext['survival_rate']*100:.1f}% ret5={ext['retention_trust5_rate']*100:.1f}% "
                f"| SelH={ext['selective_updating_harmonic']*100:.1f}% | PG={summary['env_state_deltas']['psych_gain']:+.2f}",
                flush=True,
            )

        raw_cpsy_files = [out_dir / f"{cond_filter}_cpsycoune_raw.jsonl"] if cond_filter else sorted(out_dir.glob("*_cpsycoune_raw.jsonl"))
        for rf in raw_cpsy_files:
            if not rf.exists():
                continue
            cname = rf.name.replace("_cpsycoune_raw.jsonl", "")
            if not args.overwrite and (out_dir / f"{cname}_cpsycoune_summary.json").exists():
                continue
            recs = read_jsonl(rf)
            scored, summary = judge_and_summarize_cpsycoune_static(recs, judge, judge_model_path, batch_size=args.batch_size)
            write_jsonl(out_dir / f"{cname}_cpsycoune.jsonl", scored)
            write_json(out_dir / f"{cname}_cpsycoune_summary.json", summary)
            print(f"[judge CPsyCounE-Static v4:{cname}] {summary['scores']} | chars={summary['mean_visible_chars']}", flush=True)

        raw_inter_files = [out_dir / f"{cond_filter}_cpsycoune_inter_raw.jsonl"] if cond_filter else sorted(out_dir.glob("*_cpsycoune_inter_raw.jsonl"))
        for rf in raw_inter_files:
            if not rf.exists():
                continue
            cname = rf.name.replace("_cpsycoune_inter_raw.jsonl", "")
            if not args.overwrite and (out_dir / f"{cname}_cpsycoune_inter_summary.json").exists():
                continue
            recs = read_jsonl(rf)
            for r in recs:
                for t in r.get("turns", []):
                    if t.get("action_faithfulness") is None:
                        t["_orig_faith_none"] = True
                        t["action_faithfulness"] = 1.0
            scored, summary = judge_and_summarize_alliance(recs, judge, judge_model_path, batch_size=args.batch_size)
            for r in scored:
                for t in r.get("turns", []):
                    if t.pop("_orig_faith_none", False):
                        t["action_faithfulness"] = None
            write_jsonl(out_dir / f"{cname}_cpsycoune_inter.jsonl", scored)
            write_json(out_dir / f"{cname}_cpsycoune_inter_summary.json", summary)
            print(f"[judge CPsyCounE-Inter v4:{cname}] ov={summary['overall_scores']['overall']:.3f} | rup={summary['failure_rates']['rupture_rate']*100:.1f}%", flush=True)


if __name__ == "__main__":
    main()
