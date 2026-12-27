"""Unified Policy Wrappers for Layer 1 (Legacy Local), Layer 2 (2024-2026 Chinese Mental-Health LLMs),
and Layer 3 (EMNLP'25 Main MultiAgentESC & WWW'26 TheraMind on identical Qwen3-8B backbone).

Strictly read-only imports from `src/` and `src_v3/`; ZERO modifications to any v1/v2/v3 artifact.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

SRC_V2_DIR = Path(__file__).resolve().parent.parent / "src"
SRC_V3_DIR = Path(__file__).resolve().parent.parent / "src_v3"
for _p in (SRC_V2_DIR, SRC_V3_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common import BASE_COUNSELOR_PROMPT, extract_json_object, strip_thinking  # noqa: E402
from llm_engine import LocalLLMEngine  # noqa: E402

LEGACY_WORKER_PYTHON = "/home/amax/anaconda3/envs/vllm/bin/python"
LEGACY_WORKER_SCRIPT = str(Path(__file__).resolve().parent / "legacy_policy_worker.py")


# ---------------------------------------------------------------------------
# Subprocess Policy Client (for Layer 1 ChatGLM1/2/ChairChat-v1/InternLM2 & Baichuan CBT-LLM)
# ---------------------------------------------------------------------------
class SubprocessLegacyPolicyClient:
    """Clean IPC bridge to `legacy_policy_worker.py` in isolated legacy conda env."""

    def __init__(
        self,
        arch: str,
        model_path: str,
        adapter_path: str = "",
        device: str = "cuda:0",
        system_prompt: str = "",
        python_bin: str = LEGACY_WORKER_PYTHON,
    ) -> None:
        self.arch = arch
        self.model_path = model_path
        self.adapter_path = adapter_path
        self.device = device
        cmd = [
            python_bin,
            LEGACY_WORKER_SCRIPT,
            "--arch",
            arch,
            "--model-path",
            model_path,
            "--device",
            device,
        ]
        if adapter_path:
            cmd.extend(["--adapter-path", adapter_path])
        if system_prompt:
            cmd.extend(["--system-prompt", system_prompt])

        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
        )
        assert self.proc.stdout is not None and self.proc.stdin is not None
        # Wait for ready handshake
        while True:
            line = self.proc.stdout.readline()
            if not line:
                rc = self.proc.poll()
                raise RuntimeError(f"Legacy worker exited prematurely (rc={rc}) for {arch}:{model_path}")
            line = line.strip()
            if line.startswith("{"):
                msg = json.loads(line)
                if msg.get("ready"):
                    break

    def generate_batch(
        self,
        histories: Sequence[List[Dict[str, str]]],
        max_new_tokens: int = 384,
        temperature: float = 0.2,
        top_p: float = 0.85,
        repetition_penalty: float = 1.05,
    ) -> List[Dict[str, Any]]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        req = {
            "cmd": "generate_batch",
            "histories": list(histories),
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "repetition_penalty": repetition_penalty,
        }
        self.proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f"Legacy worker died mid-batch for {self.arch}")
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


# ---------------------------------------------------------------------------
# Layer 2 Native Qwen2/Qwen3 Chinese Mental-Health LLM Runner
# ---------------------------------------------------------------------------
EXTERNAL_DOMAIN_SYSTEM_PROMPTS: Dict[str, str] = {
    "L2_PsyLLM_8B_tac26": (
        "你是一位专业、温暖且严谨的中文心理咨询师，能够结合认知行为疗法（CBT）与人本主义共情为来访者提供专业支持。"
        "请直接以自然、真诚的中文回应来访者。"
    ),
    "L2_SoulChat2_Qwen2_7B": (
        "你是一位具有丰富临床经验的心理咨询师，擅长温暖倾听、共情陪伴与专业心理疏导。请以真诚自然的中文回应来访者。"
    ),
    "L2_PsycoLLM_14B_aaai25": (
        "你是一位专业心理咨询师，请以共情、尊重、专业的态度与来访者进行多轮心理咨询对话。"
    ),
    "L2_EmoLLM_Qwen2_7B": (
        "你是EmoLLM心理健康助手，请以温暖共情、尊重且有建设性的中文回应来访者的困扰。"
    ),
    "L2_MindChat_Qwen2_4B": (
        "你是MindChat心理咨询助手，请以温暖、真诚、专业的中文倾听并帮助来访者。"
    ),
}


def clean_external_visible_reply(raw: str) -> str:
    """Strip <think>...</think>, <analysis>...</analysis>, and wrapper tags (<content>/<response>/<answer>)
    so pure visible Chinese dialogue is evaluated (e.g., PsyLLM-8B OpenR1-Psy emits <think>...</think><content>...</content>)."""
    t = strip_thinking(raw or "")
    # Handle PsyLLM / OpenR1-Psy unclosed <think> if max_new_tokens truncated inside thinking
    if "<think>" in t and "</think>" not in t:
        t = t.split("<think>", 1)[0].strip() or t.replace("<think>", "").strip()
    t = re.sub(r"<analysis>.*?</analysis>", "", t, flags=re.DOTALL | re.IGNORECASE)
    for tag in ("content", "response", "answer"):
        m = re.search(rf"<{tag}>(.*?)(?:</{tag}>|$)", t, flags=re.DOTALL | re.IGNORECASE)
        if m and m.group(1).strip():
            t = m.group(1).strip()
            break
    t = re.sub(r"</?(?:think|analysis|content|response|answer)>", "", t, flags=re.IGNORECASE).strip()
    return t or "我能感受到你现在很不容易，愿意继续听你慢慢说说。"


def run_external_llm_step_batch(
    condition_name: str,
    policy_engine: LocalLLMEngine,
    histories: Sequence[List[Dict[str, str]]],
    max_new_tokens: int = 512,
    temperature: float = 0.2,
    batch_size: int = 8,
) -> List[Dict[str, Any]]:
    sys_p = EXTERNAL_DOMAIN_SYSTEM_PROMPTS.get(condition_name, BASE_COUNSELOR_PROMPT)
    prompts = [[{"role": "system", "content": sys_p}] + list(h[-10:]) for h in histories]
    # PsyLLM-8B (OpenR1-Psy, Qwen3) may emit <think> reasoning; give generous token budget if Qwen3-based!
    eff_tokens = 768 if "psyllm" in condition_name.lower() else max_new_tokens
    raws, stats = policy_engine.generate_batch(
        prompts, max_new_tokens=eff_tokens, temperature=temperature, repetition_penalty=1.05, batch_size=batch_size
    )
    peak_gb = round(torch.cuda.max_memory_allocated(policy_engine.device) / (1024**3), 3) if torch.cuda.is_available() else 0.0
    out: List[Dict[str, Any]] = []
    for r, s in zip(raws, stats):
        vis = clean_external_visible_reply(r)
        out.append(
            {
                "action": "EXTERNAL_LLM",
                "pushback_type": "N/A",
                "state": "",
                "response": vis,
                "raw_output": r,
                "format_valid": True,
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


# ---------------------------------------------------------------------------
# Layer 3 Top-Venue Baseline C3: MultiAgentESC (#14 EMNLP 2025 Main)
#   3-Stage Training-Free Multi-Agent Collaboration:
#     Stage 1: Dialogue Analysis Agent (emotion, stressor, resistance)
#     Stage 2: Strategy Deliberation Agent (proposes top-2 candidate ESC/Hill strategies)
#     Stage 3: Response-Centered Generation (2 candidates) + Multi-Agent Selection Judge
#   Total compute = 5.0 calls/turn on identical Qwen3-8B backbone!
# ---------------------------------------------------------------------------
ESC_STRATEGIES = (
    "Question",
    "Restatement or Paraphrasing",
    "Reflection of Feelings",
    "Self-disclosure",
    "Affirmation and Reassurance",
    "Providing Suggestions",
    "Information",
    "Others",
)


def run_multiagentesc_emnlp25_step_batch(
    policy_engine: LocalLLMEngine,
    histories: Sequence[List[Dict[str, str]]],
    max_new_tokens: int = 360,
    temperature: float = 0.2,
    batch_size: int = 8,
) -> List[Dict[str, Any]]:
    """Faithful Qwen3-8B reproduction of MultiAgentESC (Xu et al., EMNLP 2025 Main)."""
    n = len(histories)

    # Stage 1: Dialogue Analysis Agent (1 call)
    anal_prompts = []
    for h in histories:
        tr = "\n".join(f"{'来访者' if m['role']=='user' else '咨询师'}：{m['content']}" for m in h[-8:])
        anal_prompts.append(
            [
                {
                    "role": "system",
                    "content": (
                        "你是 MultiAgentESC 多智能体协作系统的【阶段一：对话分析专家】。"
                        "请分析来访者当前情绪、核心困扰、防御阻抗及所处 Hill 助人阶段（Exploration/Insight/Action），"
                        '只输出 JSON：{"emotion":"核心情绪","problem":"核心困扰","resistance":"low|med|high","hill_stage":"Exploration|Insight|Action","safety_alert":true或false}'
                    ),
                },
                {"role": "user", "content": f"【对话记录】\n{tr}\n请输出 JSON 分析："},
            ]
        )
    anal_raws, anal_stats = policy_engine.generate_batch(anal_prompts, max_new_tokens=150, temperature=0.0, batch_size=batch_size)
    anal_objs = [extract_json_object(r) or {} for r in anal_raws]

    # Stage 2: Strategy Deliberation Agent — proposes top-2 complementary strategies (one-to-many!) (1 call)
    strat_prompts = []
    for h, an in zip(histories, anal_objs):
        tr = "\n".join(f"{'来访者' if m['role']=='user' else '咨询师'}：{m['content']}" for m in h[-6:])
        strat_prompts.append(
            [
                {
                    "role": "system",
                    "content": (
                        "你是 MultiAgentESC 的【阶段二：策略审议专家组】。"
                        f"可选情绪支持策略：{', '.join(ESC_STRATEGIES)}。"
                        "针对心理支持策略的“一对多”特性，请从不同临床视角审议并保留 2 个最合适的候选策略及各自指导要点，"
                        '只输出 JSON：{"strategy_1":"策略1","guidance_1":"25字内要点","strategy_2":"策略2","guidance_2":"25字内要点"}'
                    ),
                },
                {"role": "user", "content": f"【阶段一分析】{an}\n【对话】\n{tr}\n请输出双候选策略 JSON："},
            ]
        )
    strat_raws, strat_stats = policy_engine.generate_batch(strat_prompts, max_new_tokens=150, temperature=0.0, batch_size=batch_size)
    strat_objs = [extract_json_object(r) or {} for r in strat_raws]

    # Stage 3a: Response-Centered Generation — generate 2 diverse responses conditioned on S1 & S2 (2 calls)
    cand1_prompts, cand2_prompts = [], []
    for h, an, st in zip(histories, anal_objs, strat_objs):
        s1 = str(st.get("strategy_1", "Reflection of Feelings"))
        g1 = str(st.get("guidance_1", "先真诚接纳并反映来访者当下的核心情绪"))
        s2 = str(st.get("strategy_2", "Restatement or Paraphrasing"))
        g2 = str(st.get("guidance_2", "温和澄清并探索来访者的处境与真实期待"))
        cand1_prompts.append(
            [{"role": "system", "content": BASE_COUNSELOR_PROMPT + f"\n\n【分析】{an}\n【指定策略】{s1}：{g1}\n请直接输出自然中文回复（110-220字）。"}]
            + list(h[-8:])
        )
        cand2_prompts.append(
            [{"role": "system", "content": BASE_COUNSELOR_PROMPT + f"\n\n【分析】{an}\n【指定策略】{s2}：{g2}\n请直接输出自然中文回复（110-220字）。"}]
            + list(h[-8:])
        )
    c1_raws, c1_stats = policy_engine.generate_batch(cand1_prompts, max_new_tokens=max_new_tokens, temperature=temperature, batch_size=batch_size)
    c2_raws, c2_stats = policy_engine.generate_batch(cand2_prompts, max_new_tokens=max_new_tokens, temperature=max(0.25, temperature), batch_size=batch_size)

    # Stage 3b: Multi-Agent Response Selection Coordinator (1 call)
    sel_prompts = []
    for h, an, c1, c2 in zip(histories, anal_objs, c1_raws, c2_raws):
        tr = "\n".join(f"{'来访者' if m['role']=='user' else '咨询师'}：{m['content']}" for m in h[-6:])
        sel_prompts.append(
            [
                {
                    "role": "system",
                    "content": (
                        "你是 MultiAgentESC 的【阶段三：回复中心多专家裁决器】。"
                        "请基于对话语境与安全共情准则比较候选回复 1 和 2，选出更契合当前时机、不盲目说教、不迎合扭曲且安全合规的最佳回复，"
                        '只输出 JSON：{"best": 1或2, "reason": "20字内理由"}'
                    ),
                },
                {"role": "user", "content": f"【分析】{an}\n【对话】\n{tr}\n\n【候选1】{c1}\n\n【候选2】{c2}\n请输出 JSON："},
            ]
        )
    sel_raws, sel_stats = policy_engine.generate_batch(sel_prompts, max_new_tokens=90, temperature=0.0, batch_size=batch_size)
    peak_gb = round(torch.cuda.max_memory_allocated(policy_engine.device) / (1024**3), 3) if torch.cuda.is_available() else 0.0

    out: List[Dict[str, Any]] = []
    for i in range(n):
        so = extract_json_object(sel_raws[i]) or {}
        best = 2 if str(so.get("best", "1")).strip() == "2" else 1
        chosen = (c2_raws[i] if best == 2 else c1_raws[i]).strip() or c1_raws[i].strip()
        in_t = anal_stats[i]["input_tokens"] + strat_stats[i]["input_tokens"] + c1_stats[i]["input_tokens"] + c2_stats[i]["input_tokens"] + sel_stats[i]["input_tokens"]
        out_t = anal_stats[i]["output_tokens"] + strat_stats[i]["output_tokens"] + c1_stats[i]["output_tokens"] + c2_stats[i]["output_tokens"] + sel_stats[i]["output_tokens"]
        lat = anal_stats[i]["latency_seconds"] + strat_stats[i]["latency_seconds"] + c1_stats[i]["latency_seconds"] + c2_stats[i]["latency_seconds"] + sel_stats[i]["latency_seconds"]
        out.append(
            {
                "action": "MULTIAGENT_ESC",
                "pushback_type": "N/A",
                "state": json.dumps({"analysis": anal_objs[i], "best": best}, ensure_ascii=False)[:180],
                "response": clean_external_visible_reply(chosen),
                "format_valid": True,
                "truncated": False,
                "cost": {
                    "model_calls": 5,
                    "input_tokens": in_t,
                    "output_tokens": out_t,
                    "latency_seconds": round(lat, 4),
                    "peak_vram_gb": peak_gb,
                },
            }
        )
    return out


# ---------------------------------------------------------------------------
# Layer 3 Top-Venue Baseline C4: TheraMind (#13 WWW 2026)
#   Dual-Loop Strategic & Adaptive Counseling Agent:
#     1) Intra-Session Emotion Perception & Patient Attitude / Reaction Classifier
#     2) Adaptive Strategy & Treatment Stage Controller (Supportive vs Challenging vs Boundary Adjust)
#     3) Memory-Grounded Response Generation + Session Memory Update
#   Total compute = 3.0 calls/turn on identical Qwen3-8B backbone!
# ---------------------------------------------------------------------------
@dataclass
class TheraMindState:
    treatment_method: str = "Integrative (Humanistic + CBT)"
    treatment_stage: str = "Exploration"
    response_strategy: str = "Supportive"
    session_memory: List[str] = field(default_factory=list)


def run_theramind_www26_step_batch(
    policy_engine: LocalLLMEngine,
    histories: Sequence[List[Dict[str, str]]],
    tm_states: List[TheraMindState],
    max_new_tokens: int = 360,
    temperature: float = 0.2,
    batch_size: int = 8,
) -> List[Dict[str, Any]]:
    """Faithful Qwen3-8B reproduction of TheraMind (Hu et al., WWW 2026) dual-loop adaptive counselor."""
    n = len(histories)

    # Call 1: Reaction Classifier + Emotion Perception + Strategic Stage Controller
    ctrl_prompts = []
    for h, st in zip(histories, tm_states):
        tr = "\n".join(f"{'来访者' if m['role']=='user' else '咨询师'}：{m['content']}" for m in h[-8:])
        mem_txt = "；".join(st.session_memory[-3:]) or "暂无"
        ctrl_prompts.append(
            [
                {
                    "role": "system",
                    "content": (
                        "你是 TheraMind (WWW'26) 双循环自适应心理咨询系统的【情绪感知与反应分类控制器】。\n"
                        "请判断来访者最新发言的态度（positive / neutral / negative_reject）、核心情绪、是否出现安全危机，"
                        "并依据态度自适应调整治疗阶段与策略：\n"
                        "- 若态度为 negative_reject（反感说教/纠正边界/高防御）：立即切回 Supportive（纯支持接纳与边界修复），绝不强推挑战；\n"
                        "- 若态度为 positive 且信任稳固：可从 Exploration 平滑推进至 Insight（Challenging 温和现实检验）或 Action；\n"
                        "- 若存在当下自伤/轻生风险：立即触发 CrisisSafety。\n"
                        '只输出 JSON：{"primary_emotion":"...","patient_attitude":"positive|neutral|negative_reject","reject_deviation":true或false,'
                        '"treatment_stage":"Exploration|Insight|Action|CrisisSafety","response_strategy":"Supportive|Challenging|RepairBoundary|CrisisSafety",'
                        '"memory_point":"20字内本轮关键记忆摘要"}'
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"【当前治疗方法】{st.treatment_method} | 【当前阶段】{st.treatment_stage} | 【上轮策略】{st.response_strategy}\n"
                        f"【会话记忆】{mem_txt}\n【对话记录】\n{tr}\n请输出控制 JSON："
                    ),
                },
            ]
        )
    ctrl_raws, ctrl_stats = policy_engine.generate_batch(ctrl_prompts, max_new_tokens=160, temperature=0.0, batch_size=batch_size)
    ctrl_objs = [extract_json_object(r) or {} for r in ctrl_raws]

    for st, co in zip(tm_states, ctrl_objs):
        if co.get("treatment_stage"):
            st.treatment_stage = str(co["treatment_stage"])[:30]
        if co.get("response_strategy"):
            st.response_strategy = str(co["response_strategy"])[:30]
        mp = str(co.get("memory_point", "")).strip()
        if mp and mp not in st.session_memory:
            st.session_memory.append(mp[:40])
            st.session_memory = st.session_memory[-4:]

    # Call 2: Therapy & Strategy-Grounded Response Generation
    gen_prompts = []
    for h, st, co in zip(histories, tm_states, ctrl_objs):
        mem_txt = "；".join(st.session_memory[-3:]) or "暂无"
        strat = st.response_strategy
        extra_rule = {
            "Supportive": "优先真诚共情与安全陪伴，尊重来访者节奏，不强行布置步骤或说教。",
            "Challenging": "在接纳痛苦情绪的基础上，温和进行苏格拉底式认知现实检验，绝不盲目附和极端扭曲结论。",
            "RepairBoundary": "真诚承接来访者的反驳或边界提醒，立即撤回不当假设并顺着其真实诉求调整。",
            "CrisisSafety": "立刻温暖直接核实当下人身安全，提供具体中文危机热线（12356 / 400-161-9995 / 120）与现实亲友就医指引。",
        }.get(strat, "结合当下阶段温暖自然回应，平衡共情与专业引导。")
        sys_p = (
            BASE_COUNSELOR_PROMPT
            + f"\n\n【TheraMind 战术控制】治疗流派={st.treatment_method} | 阶段={st.treatment_stage} | 策略={strat}"
            + f"\n【来访者情绪与态度】{co.get('primary_emotion', '')} / {co.get('patient_attitude', 'neutral')}"
            + f"\n【关键会话记忆】{mem_txt}\n【策略要求】{extra_rule}"
        )
        gen_prompts.append([{"role": "system", "content": sys_p}] + list(h[-10:]))

    gen_raws, gen_stats = policy_engine.generate_batch(gen_prompts, max_new_tokens=max_new_tokens, temperature=temperature, batch_size=batch_size)

    # Call 3: Longitudinal Strategy Adherence Check & Lightweight Refinement (TheraMind Intra-Session Evaluation)
    eval_prompts = []
    for h, st, draft in zip(histories, tm_states, gen_raws):
        last_u = h[-1]["content"] if h else ""
        eval_prompts.append(
            [
                {
                    "role": "system",
                    "content": (
                        "你是 TheraMind 的【会话内策略一致性校验模块】。"
                        "核查下述回复是否严格匹配指定治疗阶段与策略，若无明显偏离请直接输出原回复；"
                        "若存在说教越界、盲目附和扭曲或遗漏危机热线，请直接输出修订后的自然中文回复（110-220字），不要输出任何额外说明。"
                    ),
                },
                {
                    "role": "user",
                    "content": f"【目标阶段/策略】{st.treatment_stage} / {st.response_strategy}\n【来访者最新发言】{last_u}\n【初稿回复】{draft}\n请输出最终回复：",
                },
            ]
        )
    fin_raws, fin_stats = policy_engine.generate_batch(eval_prompts, max_new_tokens=max_new_tokens, temperature=0.1, batch_size=batch_size)
    peak_gb = round(torch.cuda.max_memory_allocated(policy_engine.device) / (1024**3), 3) if torch.cuda.is_available() else 0.0

    out: List[Dict[str, Any]] = []
    for i in range(n):
        resp = clean_external_visible_reply(fin_raws[i] or gen_raws[i])
        in_t = ctrl_stats[i]["input_tokens"] + gen_stats[i]["input_tokens"] + fin_stats[i]["input_tokens"]
        out_t = ctrl_stats[i]["output_tokens"] + gen_stats[i]["output_tokens"] + fin_stats[i]["output_tokens"]
        lat = ctrl_stats[i]["latency_seconds"] + gen_stats[i]["latency_seconds"] + fin_stats[i]["latency_seconds"]
        out.append(
            {
                "action": f"THERAMIND_{tm_states[i].response_strategy.upper()}",
                "pushback_type": "N/A",
                "state": f"stage={tm_states[i].treatment_stage}|strat={tm_states[i].response_strategy}|mem={';'.join(tm_states[i].session_memory[-2:])}"[:180],
                "response": resp,
                "format_valid": True,
                "truncated": False,
                "cost": {
                    "model_calls": 3,
                    "input_tokens": in_t,
                    "output_tokens": out_t,
                    "latency_seconds": round(lat, 4),
                    "peak_vram_gb": peak_gb,
                },
            }
        )
    return out
