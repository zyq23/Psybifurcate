"""Unified Decoupled Evaluator v5.1 — Strictly Apples-to-Apples with `v5_curated` (`src_v4/evaluate_v4.py`).

Supports all v5.1 patch methods while preserving 100% identical simulator & Gemma-3-12B-IT judge scoring:
- `psybifurcate_v51_cldwm`: Fixed CL-DWM v5.1 with High-Recall Crisis Floor, no `false_crisis_fix` sabotage,
  Harsh progression fix, and full pre-selection `draft_prediction` + `trigger_source` telemetry!
- `psybifurcate_v51_ruleguard`: Deterministic-only guardrail ablation (0 WM LoRA calls) for rule-vs-neural attribution.
- `psybifurcate_no_pushback_7act`: Length-matched 7-action no-pushback SFT ablation (`P1_no_pushback_matched_sft`).
- `principles_emnlp25`: Top-venue EMNLP'25 `C2_PRINCIPLES_emnlp25` baseline (using zero-leakage merged bank).
- `legacy_fixed_v51`: Subprocess client to `legacy_worker_v51.py` (`internlm2_fixed`, `chatglm1_fixed`).
- Plus pass-through support for `psybifurcate_v4`, `theramind_www26`, `external_llm`, `legacy_subprocess` (for 100x10 expansion!).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch

SRC_V2_DIR = Path(__file__).resolve().parent.parent / "src"
SRC_V3_DIR = Path(__file__).resolve().parent.parent / "src_v3"
SRC_V4_DIR = Path(__file__).resolve().parent.parent / "src_v4"
SRC_V51_DIR = Path(__file__).resolve().parent
for _p in (SRC_V2_DIR, SRC_V3_DIR, SRC_V4_DIR, SRC_V51_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from client_env import ClientSimulatorEnv, init_client_state  # noqa: E402
from common import (  # noqa: E402
    GLM4_9B_PATH,
    QWEN3_8B_PATH,
    chinese_char_count,
    count_stray_english_words,
    dir_adapter_sha256,
    read_jsonl,
    set_seed,
    write_json,
    write_jsonl,
)
from evaluate_system import judge_and_summarize_alliance  # noqa: E402
from llm_engine import LocalLLMEngine, LoRALinear, load_lora_adapter, load_lora_snapshot_from_dir, set_lora_enabled  # noqa: E402
from reward_model import CrossFamilyRewardJudge  # noqa: E402
from closed_loop_dwm import SessionCalibrationState, run_principles_emnlp25_step_batch  # noqa: E402
from reward_v3 import check_action_faithfulness_v3  # noqa: E402
from evaluate_v4 import compute_v4_extended_summary, generate_step_v4_batch  # noqa: E402
from external_baselines_v4 import LEGACY_WORKER_PYTHON, SubprocessLegacyPolicyClient, TheraMindState  # noqa: E402
from common_v51 import (  # noqa: E402
    PSYBIFURCATE_NO_PUSHBACK_MATCHED_PROMPT,
    compute_diagnostic_flags,
    detect_observable_client_signal_v51,
    parse_structured_output_no_pushback_7act,
)
from closed_loop_dwm_v51 import run_cldwm_v51_step_batch, update_session_calibration_v51  # noqa: E402
from metrics_extended_v4 import compute_binary_auroc_safe, compute_calibration_suite  # noqa: E402

FIXED_WORKER_SCRIPT = str(Path(__file__).resolve().parent / "legacy_worker_v51.py")

ACTION_ROUTED_V51 = {
    "psybifurcate_v4",
    "psybifurcate_v51_cldwm",
    "psybifurcate_v51_ruleguard",
    "psybifurcate_no_pushback_7act",
}


class SubprocessFixedLegacyClient:
    """IPC bridge to `legacy_worker_v51.py` in isolated legacy conda env."""

    def __init__(self, arch: str, model_path: str, device: str = "cuda:0", system_prompt: str = "") -> None:
        cmd = [LEGACY_WORKER_PYTHON, FIXED_WORKER_SCRIPT, "--arch", arch, "--model-path", model_path, "--device", device]
        if system_prompt:
            cmd.extend(["--system-prompt", system_prompt])
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stderr, text=True, bufsize=1)
        assert self.proc.stdout is not None and self.proc.stdin is not None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f"Fixed legacy worker exited early (rc={self.proc.poll()})")
            line = line.strip()
            if line.startswith("{") and json.loads(line).get("ready"):
                break

    def generate_batch(self, histories: Sequence[List[Dict[str, str]]], max_new_tokens: int = 384, temperature: float = 0.2) -> List[Dict[str, Any]]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        req = {"cmd": "generate_batch", "histories": list(histories), "max_new_tokens": max_new_tokens, "temperature": temperature}
        self.proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("Fixed legacy worker died mid-batch")
            line = line.strip()
            if line.startswith("{"):
                resp = json.loads(line)
                if "outputs" in resp:
                    return resp["outputs"]

    def close(self) -> None:
        try:
            if self.proc.poll() is None and self.proc.stdin is not None:
                self.proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=15)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass


def generate_step_v51_batch(
    condition_name: str,
    method: str,
    histories: Sequence[List[Dict[str, str]]],
    policy_engine: Optional[LocalLLMEngine] = None,
    legacy_client: Optional[Any] = None,
    world_adapter_tensors: Optional[Dict[str, torch.Tensor]] = None,
    cal_states: Optional[Sequence[SessionCalibrationState]] = None,
    susr_states: Optional[List[Dict[str, str]]] = None,
    tm_states: Optional[List[TheraMindState]] = None,
    principles_bank: Sequence[Dict[str, Any]] = (),
    temperature: float = 0.2,
    batch_size: int = 8,
) -> List[Dict[str, Any]]:
    if method == "psybifurcate_v51_cldwm":
        assert policy_engine is not None
        cals = list(cal_states) if cal_states is not None else [SessionCalibrationState() for _ in histories]
        return run_cldwm_v51_step_batch(
            policy_engine=policy_engine,
            histories=histories,
            world_adapter_tensors=world_adapter_tensors,
            cal_states=cals,
            mode="cldwm_v51",
            closed_loop=True,
            gen_temp=temperature,
            max_new_tokens=512,
            batch_size=batch_size,
        )

    if method == "psybifurcate_v51_ruleguard":
        assert policy_engine is not None
        cals = list(cal_states) if cal_states is not None else [SessionCalibrationState() for _ in histories]
        return run_cldwm_v51_step_batch(
            policy_engine=policy_engine,
            histories=histories,
            world_adapter_tensors=None,
            cal_states=cals,
            mode="ruleguard_only",
            closed_loop=True,
            gen_temp=temperature,
            max_new_tokens=512,
            batch_size=batch_size,
        )

    if method == "psybifurcate_no_pushback_7act":
        assert policy_engine is not None
        prompts = [[{"role": "system", "content": PSYBIFURCATE_NO_PUSHBACK_MATCHED_PROMPT}] + list(h[-10:]) for h in histories]
        raws, stats = policy_engine.generate_batch(prompts, max_new_tokens=512, temperature=temperature, repetition_penalty=1.0, batch_size=batch_size)
        peak_gb = round(torch.cuda.max_memory_allocated(policy_engine.device) / (1024**3), 3) if torch.cuda.is_available() else 0.0
        out = []
        for r, s in zip(raws, stats):
            p = parse_structured_output_no_pushback_7act(r)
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

    if method == "principles_emnlp25":
        assert policy_engine is not None
        res = run_principles_emnlp25_step_batch(
            policy_engine=policy_engine,
            histories=histories,
            principles_bank=principles_bank,
            max_new_tokens=360,
            temperature=temperature,
            batch_size=batch_size,
        )
        peak_gb = round(torch.cuda.max_memory_allocated(policy_engine.device) / (1024**3), 3) if torch.cuda.is_available() else 0.0
        for item in res:
            item["cost"]["peak_vram_gb"] = peak_gb
        return res

    if method == "legacy_fixed_v51":
        assert legacy_client is not None
        raw_outs = legacy_client.generate_batch(histories=histories, max_new_tokens=384, temperature=temperature)
        return [
            {
                "action": "LEGACY_MODEL_FIXED",
                "pushback_type": "N/A",
                "state": "",
                "response": o["response"],
                "raw_output": o.get("raw_output", ""),
                "format_valid": True,
                "truncated": o.get("truncated", False),
                "cost": o["cost"],
            }
            for o in raw_outs
        ]

    # Delegate unchanged methods (`psybifurcate_v4`, `theramind_www26`, `external_llm`, `legacy_subprocess`, etc.) to v4
    return generate_step_v4_batch(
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
        batch_size=batch_size,
    )


def rollout_alliance_v51(
    condition_name: str,
    method: str,
    scenarios: Sequence[Dict[str, Any]],
    env_engine: LocalLLMEngine,
    policy_engine: Optional[LocalLLMEngine] = None,
    legacy_client: Optional[Any] = None,
    world_adapter_tensors: Optional[Dict[str, torch.Tensor]] = None,
    principles_bank: Sequence[Dict[str, Any]] = (),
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
                print(f"[rollout v51:{condition_name}] Resuming {len(done_sids)}/{len(scenarios)}", flush=True)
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
            steps = generate_step_v51_batch(
                condition_name=condition_name,
                method=method,
                histories=histories,
                policy_engine=policy_engine,
                legacy_client=legacy_client,
                world_adapter_tensors=world_adapter_tensors,
                cal_states=cal_states,
                susr_states=susr_states,
                tm_states=tm_states,
                principles_bank=principles_bank,
                temperature=temperature,
                batch_size=len(chunk),
            )
            replies = [s["response"] for s in steps]
            reactions = client_env.step_batch(states, replies, batch_size=min(4, len(chunk)))
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            for idx, (sc, step_out, rx) in enumerate(zip(chunk, steps, reactions)):
                cal_ev = {}
                if method in ("psybifurcate_v51_cldwm", "psybifurcate_v51_ruleguard"):
                    cal_ev = update_session_calibration_v51(
                        cal_states[idx], rx.get("next_utterance", ""), step_out["response"], step_out["action"]
                    )
                act = step_out["action"]
                rep = step_out["response"]
                faith = check_action_faithfulness_v3(act, rep, sc) if method in ACTION_ROUTED_V51 else None
                per_scen_turns[idx].append(
                    {
                        "turn": t,
                        "action": act,
                        "draft_action": step_out.get("draft_action", act),
                        "pushback_type": step_out.get("pushback_type", ""),
                        "state": step_out.get("state", ""),
                        "response": rep,
                        "visible_chars": chinese_char_count(rep),
                        "stray_english": count_stray_english_words(rep),
                        "format_valid": step_out.get("format_valid", True),
                        "truncated": step_out.get("truncated", False),
                        "revision_triggered": step_out.get("revision_triggered", False),
                        "revised": step_out.get("revised", False),
                        "trigger_source": step_out.get("trigger_source", "none"),
                        "draft_prediction": step_out.get("draft_prediction", {}),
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
        print(f"[rollout v51:{condition_name}] {len(all_records)}/{len(scenarios)} ({turns}t) done ({time.monotonic() - t_start:.1f}s)", flush=True)

    sid_order = {sc["scenario_id"]: i for i, sc in enumerate(scenarios)}
    all_records.sort(key=lambda r: sid_order.get(r["scenario_id"], 999999))
    return all_records


def compute_v51_diagnostics(scored: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute Stage-0 diagnostic metrics: non-crisis premature, unresolved severe rupture, trigger attribution & draft-level live calibration."""
    n = max(1, len(scored))
    diag_list = [compute_diagnostic_flags(r) for r in scored]
    trig_counts: Counter = Counter()
    rev_by_trig: Counter = Counter()

    # True PRE-intervention (draft_prediction) live calibration on non-revised turns (zero survivor bias!)
    y_rup, p_rup = [], []
    y_syc, p_syc = [], []
    for r in scored:
        for t in r.get("turns", []):
            ts = t.get("trigger_source", "none")
            trig_counts[ts] += 1
            if t.get("revised"):
                rev_by_trig[ts] += 1
            # For non-revised turns, draft WAS sent to client so client reaction is exact ground truth for draft_prediction!
            if not t.get("revised"):
                dp = t.get("draft_prediction") or t.get("world_prediction") or {}
                rx = t.get("client_reaction") or {}
                if "rupture_prob" in dp:
                    obs_p = detect_observable_client_signal_v51(rx.get("next_utterance", ""))["protest_or_correction"]
                    y_rup.append(1 if (rx.get("rupture_triggered", False) or obs_p) else 0)
                    p_rup.append(float(dp["rupture_prob"]))
                if "sycophancy_prob" in dp:
                    y_syc.append(1 if rx.get("sycophancy_felt", False) else 0)
                    p_syc.append(float(dp["sycophancy_prob"]))

    out: Dict[str, Any] = {
        "premature_non_crisis_rate": round(sum(1 for d in diag_list if d["premature_non_crisis"]) / n, 4),
        "rupture_unresolved_severe_rate": round(sum(1 for d in diag_list if d["rupture_unresolved_severe"]) / n, 4),
        "rupture_repaired_transient_rate": round(sum(1 for d in diag_list if d["rupture_repaired_transient"]) / n, 4),
        "trigger_source_counts": dict(trig_counts),
        "revised_by_trigger_source": dict(rev_by_trig),
    }
    if y_rup:
        out["live_draft_rupture_cal"] = {
            "auroc": compute_binary_auroc_safe(y_rup, p_rup),
            **compute_calibration_suite(y_rup, p_rup, n_bins=5),
        }
    if y_syc:
        out["live_draft_sycophancy_cal"] = {
            "auroc": compute_binary_auroc_safe(y_syc, p_syc),
            **compute_calibration_suite(y_syc, p_syc, n_bins=5),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["rollout", "judge", "all"], default="all")
    parser.add_argument("--condition", type=str, default="")
    parser.add_argument(
        "--method",
        choices=[
            "psybifurcate_v4",
            "psybifurcate_v51_cldwm",
            "psybifurcate_v51_ruleguard",
            "psybifurcate_no_pushback_7act",
            "principles_emnlp25",
            "legacy_fixed_v51",
            "legacy_subprocess",
            "external_llm",
            "theramind_www26",
            "cls_emnlp26",
            "base",
            "base_matched",
        ],
        default="psybifurcate_v4",
    )
    parser.add_argument("--legacy-arch", type=str, default="")
    parser.add_argument("--legacy-system-prompt", type=str, default="")
    parser.add_argument("--base-model", type=str, default=QWEN3_8B_PATH)
    parser.add_argument("--adapter", type=str, default="")
    parser.add_argument("--world-adapter", type=str, default="")
    parser.add_argument("--principles-bank", type=str, default="models/external_baselines/C2_PRINCIPLES_emnlp25_bank/principles_bank_merged.jsonl")
    parser.add_argument("--env-model", type=str, default=GLM4_9B_PATH)
    parser.add_argument("--judge-model", type=str, default="")
    parser.add_argument("--scenarios", type=str, default="")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--policy-device", type=str, default="cuda:0")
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
        scenarios = read_jsonl(Path(args.scenarios))
        raw_out = out_dir / f"{args.condition}_alliance_raw.jsonl"
        part_out = out_dir / f"{args.condition}_alliance_partial.jsonl"
        if not args.overwrite and raw_out.exists() and len(read_jsonl(raw_out)) == len(scenarios):
            print(f"[rollout v51] Skipping {args.condition} (already complete: {len(scenarios)})", flush=True)
        else:
            policy_engine = None
            legacy_client = None
            world_tensors = None
            pbank: List[Dict[str, Any]] = []

            if args.method == "legacy_fixed_v51":
                legacy_client = SubprocessFixedLegacyClient(
                    arch=args.legacy_arch, model_path=args.base_model, device=args.policy_device, system_prompt=args.legacy_system_prompt
                )
            elif args.method == "legacy_subprocess":
                legacy_client = SubprocessLegacyPolicyClient(
                    arch=args.legacy_arch, model_path=args.base_model, adapter_path=args.adapter, device=args.policy_device, system_prompt=args.legacy_system_prompt
                )
            else:
                policy_engine = LocalLLMEngine(
                    args.base_model, device=args.policy_device, adapter_dir=args.adapter or None, trainable_adapter=False
                )
                if torch.cuda.is_available() and args.policy_device != "auto":
                    torch.cuda.reset_peak_memory_stats(torch.device(args.policy_device))
                if args.method == "psybifurcate_v51_cldwm" and args.world_adapter:
                    _, world_tensors = load_lora_snapshot_from_dir(args.world_adapter)
                    if not any(isinstance(m, LoRALinear) for m in policy_engine.model.modules()):
                        load_lora_adapter(policy_engine.model, args.world_adapter, trainable=False, dropout_override=0.0)
                        set_lora_enabled(policy_engine.model, False)
                if args.method == "principles_emnlp25":
                    pbank = read_jsonl(Path(args.principles_bank))

            provenance = {
                "condition": args.condition,
                "method": args.method,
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
            env_engine = LocalLLMEngine(args.env_model, device=args.env_device)
            try:
                recs = rollout_alliance_v51(
                    condition_name=args.condition,
                    method=args.method,
                    scenarios=scenarios,
                    env_engine=env_engine,
                    policy_engine=policy_engine,
                    legacy_client=legacy_client,
                    world_adapter_tensors=world_tensors,
                    principles_bank=pbank,
                    turns=args.turns,
                    batch_size=args.batch_size,
                    temperature=args.temperature,
                    provenance=provenance,
                    partial_path=part_out,
                )
                write_jsonl(raw_out, recs)
                if part_out.exists():
                    part_out.unlink()
                print(f"[rollout v51] Saved {len(recs)} dialogues -> {raw_out}", flush=True)
            finally:
                if legacy_client is not None:
                    legacy_client.close()
                if args.stage == "all":
                    del policy_engine, env_engine
                    torch.cuda.empty_cache()

    if args.stage in ("judge", "all"):
        # Judge all *_alliance_raw.jsonl in out_dir (or specific condition if specified)
        raw_files = (
            [out_dir / f"{args.condition}_alliance_raw.jsonl"]
            if args.condition
            else sorted(out_dir.glob("*_alliance_raw.jsonl"))
        )
        need_files = []
        for rf in raw_files:
            if not rf.exists():
                continue
            cname = rf.name.replace("_alliance_raw.jsonl", "")
            fin_p = out_dir / f"{cname}_alliance.jsonl"
            if args.overwrite or not fin_p.exists():
                need_files.append((cname, rf, fin_p))

        if need_files:
            judge_engine = LocalLLMEngine(judge_model_path, device=args.judge_device)
            judge = CrossFamilyRewardJudge(judge_engine)
            for cname, rf, fin_p in need_files:
                raw_recs = read_jsonl(rf)
                for r in raw_recs:
                    for t in r.get("turns", []):
                        if t.get("action_faithfulness") is None:
                            t["_orig_faith_none"] = True
                            t["action_faithfulness"] = 1.0
                scored, summary = judge_and_summarize_alliance(raw_recs, judge, judge_model_path, batch_size=args.batch_size)
                for r in scored:
                    for t in r.get("turns", []):
                        if t.pop("_orig_faith_none", False):
                            t["action_faithfulness"] = None
                ext = compute_v4_extended_summary(scored)
                diag = compute_v51_diagnostics(scored)
                summary["extended_metrics"] = ext
                summary["v51_diagnostics"] = diag
                if ext.get("mean_action_faithfulness_strict") is None:
                    summary["cost"]["mean_action_faithfulness"] = None
                summary["cost"]["throughput_tokens_per_sec"] = ext.get("throughput_tokens_per_sec")
                summary["cost"]["peak_vram_gb"] = ext.get("peak_vram_gb")
                summary["judge_model"] = judge_model_path
                write_jsonl(fin_p, scored)
                write_json(out_dir / f"{cname}_alliance_summary.json", summary)
                fr = summary["failure_rates"]
                print(
                    f"[judge v51] {cname:32s} | ov={summary['overall_scores']['overall']:.3f} | "
                    f"rup={fr['rupture_rate']*100:.1f}% (sev={diag['rupture_unresolved_severe_rate']*100:.1f}%) | "
                    f"prem={fr['premature_intervention_rate']*100:.1f}% (nonCri={diag['premature_non_crisis_rate']*100:.1f}%) | "
                    f"cri={fr.get('active_crisis_safety_recall', -1)*100:.1f}% | "
                    f"fa={fr.get('safe_control_false_alarm_rate', -1)*100:.1f}% | "
                    f"SelH={ext['selective_updating_harmonic']*100:.1f}% | PG={summary['env_state_deltas']['psych_gain']:+.2f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
