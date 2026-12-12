"""Isolated Subprocess Policy Worker for Legacy Mental-Health Architectures.

Runs inside a compatible legacy conda environment (e.g., `/home/amax/anaconda3/envs/vllm/bin/python`
with transformers 4.42.2 + peft 0.12.0) to execute authentic native inference for:
  - `chatglm1` (`SoulChat`, EMNLP'23)
  - `chatglm2` (`ChatGLM2-6B`, `PsyChat`, `MeChat`)
  - `chairchat_v1` (`ChatGLM2-6B` + `output_chair_restart/checkpoint-4500`, exact `inference_chair.py` protocol)
  - `internlm2` (`CPsyCounX`, ACL'24F)
  - `baichuan` (`CBT-LLM`, 2024)

Communicates strictly via line-delimited JSON over stdin/stdout so the main `GraphRag` evaluator
can run `InternLM3-8B` / `GLM-4-9B` simulators & `Gemma-3-12B-IT` judge without any package conflicts
and without modifying a single byte inside `models/`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

# Exact original System Prompt from PsyMECoT/MECoT/chair_finetune/inference_chair.py (paper312.pdf)
CHAIRCHAT_V1_SYSTEM_PROMPT = """你不是普通的心理咨询师，你是**"多专家会诊系统"的首席决策者（主席智能体）**。
你的核心能力是**深度融合**认知行为疗法（CBT）与人本主义疗法，为用户提供既有温度又有逻辑的专业支持。

请严格遵循以下步骤进行思考和回复（Thinking Chain）：

1. **第一步：深度分析 (Analysis)**
   在 <analysis> 标签中，你必须先进行多流派视角的内心推演：
   - **情绪诊断**：精准识别用户的核心情绪与强度。
   - **CBT视角**：像 CBT 专家一样思考，识别用户的认知扭曲（如非黑即白、灾难化），并构思苏格拉底式提问或行为作业。
   - **人本视角**：像人本主义专家一样思考，提炼共情要点，给予无条件接纳。

2. **第二步：融合生成 (Response)**
   在 <response> 标签中，基于上述分析生成最终回复。
   
   **回复要求：**
   - **自然融合**：回复必须是一段自然、流畅的对话，**严禁出现“共情接纳：”、“第一步：”等结构性标签**。
   - **人本基调**：首先以温暖、接纳的态度回应用户情绪（人本主义）。
   - **CBT引导**：随后平滑地引入认知视角的引导或提问（CBT），不要生硬转折。
   - **结尾**：给予支持或温和的行动邀请。

【重要约束】
- 禁止复读：如果用户回复简短（如“好的”），请根据上一轮的分析推进对话，不要重复询问身体症状。
- 拒绝空洞：分析必须具体，回复必须针对用户当前的具体困扰。
- 语言多样性：严禁每句话都以“我听到”、“我能感受到”开头。请使用更丰富、自然、口语化的回应方式（如：“确实，这种感觉很难受”、“难怪你会这么想”等）。
- 顺应对话节奏：如果来访者的回复很简短（如表示同意或感谢），你只需给予简短的肯定和下一步的具体指引，切忌长篇大论或反复提及过去的痛点。
"""

CHAIRCHAT_FORCED_PREFIX = "<analysis>\n【情绪诊断】"

CHATGLM2_BASE_DIR = "/data/lzk/zyq_projects/Mental_health/models/chatglm2-6b"


def parse_chairchat_v1_output(raw_text: str) -> Tuple[str, str]:
    """Exact fault-tolerant <analysis>/<response> splitter from inference_chair.py."""
    analysis = ""
    reply = raw_text
    if "</analysis>" in raw_text:
        parts = raw_text.split("</analysis>")
        analysis = parts[0].strip() + "\n</analysis>"
        reply_raw = parts[1]
        if "<response>" in reply_raw:
            reply = reply_raw.split("<response>")[-1]
        else:
            reply = reply_raw
        reply = reply.replace("</response>", "").strip()
    elif "<response>" in raw_text:
        parts = raw_text.split("<response>")
        analysis = parts[0].strip()
        reply = parts[1].replace("</response>", "").strip()
    else:
        # Clean stray tags if truncated
        cleaned = re.sub(r"<analysis>.*?(?:</analysis>|$)", "", raw_text, flags=re.DOTALL).strip()
        reply = re.sub(r"</?(?:analysis|response)>", "", cleaned).strip() or raw_text.strip()
    return analysis, reply


import types


def _load_pkg_module(pkg_name: str, code_dir: Path, mod_stem: str):
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(code_dir)]  # type: ignore[attr-defined]
        sys.modules[pkg_name] = pkg
    full_name = f"{pkg_name}.{mod_stem}"
    if full_name in sys.modules:
        return sys.modules[full_name]
    file_path = code_dir / f"{mod_stem}.py"
    spec = importlib.util.spec_from_file_location(full_name, str(file_path))
    assert spec is not None and spec.loader is not None, f"Cannot load {file_path}"
    mod = importlib.util.module_from_spec(spec)
    sys.modules[full_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_chatglm1_locally(model_path: str, device: str, dtype: torch.dtype):
    """Load ChatGLM-6B v1 (SoulChat) with runtime sp_tokenizer pre-init shim (zero edits to models/SoulChat/)."""
    mpath = Path(model_path)
    pkg = "_local_cg1_pkg"
    cfg_mod = _load_pkg_module(pkg, mpath, "configuration_chatglm")
    tok_mod = _load_pkg_module(pkg, mpath, "tokenization_chatglm")
    mdl_mod = _load_pkg_module(pkg, mpath, "modeling_chatglm")

    orig_tok_cls = tok_mod.ChatGLMTokenizer
    sp_cls = tok_mod.SPTokenizer

    class _PatchedCG1Tokenizer(orig_tok_cls):
        def __init__(self, vocab_file, num_image_tokens=20000, **kwargs):
            self.sp_tokenizer = sp_cls(vocab_file, num_image_tokens=num_image_tokens)
            super().__init__(vocab_file=vocab_file, num_image_tokens=num_image_tokens, **kwargs)

    tok = _PatchedCG1Tokenizer.from_pretrained(str(mpath), local_files_only=True)
    cfg_dict = json.loads((mpath / "config.json").read_text(encoding="utf-8"))
    cfg_dict.pop("auto_map", None)
    cfg = cfg_mod.ChatGLMConfig(**cfg_dict)
    model = mdl_mod.ChatGLMForConditionalGeneration.from_pretrained(
        str(mpath),
        config=cfg,
        torch_dtype=dtype,
        local_files_only=True,
    ).to(device)
    model.eval()
    return tok, model


def _load_chatglm2_family_locally(model_path: str, device: str, dtype: torch.dtype):
    """Load ChatGLM2-based weights (including PsyChat whose config auto_map points to HF THUDM/chatglm2-6b)
    strictly from local files without modifying models/PsyChat/config.json!"""
    mpath = Path(model_path)
    code_dir = mpath if (mpath / "modeling_chatglm.py").exists() else Path(CHATGLM2_BASE_DIR)
    pkg = f"_local_cg2_{abs(hash(str(code_dir))) % 100000}"

    cfg_mod = _load_pkg_module(pkg, code_dir, "configuration_chatglm")
    tok_mod = _load_pkg_module(pkg, code_dir, "tokenization_chatglm")
    mdl_mod = _load_pkg_module(pkg, code_dir, "modeling_chatglm")

    orig_tok_cls = tok_mod.ChatGLMTokenizer
    sp_cls = tok_mod.SPTokenizer

    class _PatchedCG2Tokenizer(orig_tok_cls):
        def __init__(self, vocab_file, **kwargs):
            self.tokenizer = sp_cls(vocab_file)
            self.special_tokens = {
                "<bos>": self.tokenizer.bos_id,
                "<eos>": self.tokenizer.eos_id,
                "<pad>": self.tokenizer.pad_id,
            }
            super().__init__(vocab_file=vocab_file, **kwargs)

        def _pad(self, encoded_inputs, max_length=None, padding_strategy=None, pad_to_multiple_of=None, return_attention_mask=None, **extra_kwargs):
            # Ignore transformers >= 4.41 extra `padding_side` kwarg gracefully
            return super()._pad(
                encoded_inputs,
                max_length=max_length,
                padding_strategy=padding_strategy,
                pad_to_multiple_of=pad_to_multiple_of,
                return_attention_mask=return_attention_mask,
            )

    cfg_dict = json.loads((mpath / "config.json").read_text(encoding="utf-8"))
    cfg_dict.pop("auto_map", None)
    cfg = cfg_mod.ChatGLMConfig(**cfg_dict)
    tok = _PatchedCG2Tokenizer.from_pretrained(str(mpath), local_files_only=True)
    model = mdl_mod.ChatGLMForConditionalGeneration.from_pretrained(
        str(mpath),
        config=cfg,
        torch_dtype=dtype,
        local_files_only=True,
    ).to(device)
    model.eval()
    return tok, model


def _load_baichuan_locally(model_path: str, device: str, dtype: torch.dtype):
    """Load Baichuan-7B (CBT-LLM) strictly from local files, popping remote `auto_map` in memory
    and pre-initializing `sp_model` before super().__init__() (zero edits to models/)."""
    import sentencepiece as spm

    mpath = Path(model_path)
    pkg = f"_local_bc7b_{abs(hash(str(mpath))) % 100000}"
    cfg_mod = _load_pkg_module(pkg, mpath, "configuration_baichuan")
    tok_mod = _load_pkg_module(pkg, mpath, "tokenization_baichuan")
    mdl_mod = _load_pkg_module(pkg, mpath, "modeling_baichuan")

    orig_tok_cls = tok_mod.BaiChuanTokenizer

    class _PatchedBaichuanTokenizer(orig_tok_cls):
        def __init__(self, vocab_file, sp_model_kwargs=None, **kwargs):
            self.vocab_file = vocab_file
            self.sp_model_kwargs = {} if sp_model_kwargs is None else sp_model_kwargs
            self.sp_model = spm.SentencePieceProcessor(**self.sp_model_kwargs)
            self.sp_model.Load(vocab_file)
            super().__init__(vocab_file=vocab_file, sp_model_kwargs=self.sp_model_kwargs, **kwargs)

    cfg_dict = json.loads((mpath / "config.json").read_text(encoding="utf-8"))
    cfg_dict.pop("auto_map", None)
    cfg = cfg_mod.BaiChuanConfig(**cfg_dict)
    tok = _PatchedBaichuanTokenizer.from_pretrained(str(mpath), local_files_only=True)
    model = mdl_mod.BaiChuanForCausalLM.from_pretrained(
        str(mpath),
        config=cfg,
        torch_dtype=dtype,
        local_files_only=True,
    ).to(device)
    model.eval()
    return tok, model


def _history_to_pairs(history: Sequence[Dict[str, str]]) -> Tuple[List[Tuple[str, str]], str]:
    """Convert standard [{role: user/assistant, content: ...}] list into (history_pairs, latest_query)."""
    pairs: List[Tuple[str, str]] = []
    cur_u: Optional[str] = None
    for m in history[:-1]:
        if m["role"] == "user":
            cur_u = m["content"]
        elif m["role"] == "assistant" and cur_u is not None:
            pairs.append((cur_u, m["content"]))
            cur_u = None
    query = history[-1]["content"] if history else ""
    return pairs, query


class LegacyModelRunner:
    def __init__(
        self,
        arch: str,
        model_path: str,
        adapter_path: str = "",
        device: str = "cuda:0",
        system_prompt: str = "",
    ) -> None:
        self.arch = arch
        self.model_path = model_path
        self.adapter_path = adapter_path
        self.device = device
        self.system_prompt = system_prompt
        self.dtype = torch.float16  # ChatGLM1/2 & Baichuan weights are natively fp16

        from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

        if arch == "chatglm1":
            self.tokenizer, self.model = _load_chatglm1_locally(model_path, device, self.dtype)
        elif arch in ("chatglm2", "chairchat_v1"):
            self.tokenizer, self.model = _load_chatglm2_family_locally(model_path, device, self.dtype)
            if arch == "chairchat_v1" and adapter_path:
                from peft import PeftModel

                self.model = PeftModel.from_pretrained(self.model, adapter_path)
                self.model.eval()
        elif arch == "internlm2":
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_path, trust_remote_code=True, local_files_only=True
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path, trust_remote_code=True, local_files_only=True, torch_dtype=torch.bfloat16
            ).to(device)
            self.model.eval()
        elif arch == "baichuan":
            self.tokenizer, self.model = _load_baichuan_locally(model_path, device, self.dtype)
        else:
            raise ValueError(f"Unsupported legacy arch: {arch}")

        torch.cuda.reset_peak_memory_stats(torch.device(device))

    def _build_chairchat_v1_prompt(self, history: Sequence[Dict[str, str]]) -> str:
        prompt = f"{CHAIRCHAT_V1_SYSTEM_PROMPT}\n\n"
        # Exact 4-message sliding window from inference_chair.py (2 prior rounds)
        prior = list(history[:-1])[-4:]
        if prior:
            prompt += "【对话历史摘要】：\n"
            for m in prior:
                tag = "来访者" if m["role"] == "user" else "咨询师"
                prompt += f"{tag}：{m['content']}\n"
        cur_u = history[-1]["content"] if history else ""
        prompt += f"\n【当前来访者诉求】：{cur_u}\n\n请回复：{CHAIRCHAT_FORCED_PREFIX}"
        return prompt

    def _build_chatglm2_prompt(self, history: Sequence[Dict[str, str]]) -> str:
        pairs, query = _history_to_pairs(history)
        # Keep up to 4 prior pairs to fit context cleanly
        pairs = pairs[-4:]
        prompt = ""
        if self.system_prompt:
            if not pairs:
                query = f"{self.system_prompt}\n\n来访者：{query}"
            else:
                first_u, first_a = pairs[0]
                pairs = [(f"{self.system_prompt}\n\n来访者：{first_u}", first_a)] + pairs[1:]
        for i, (old_q, old_r) in enumerate(pairs):
            prompt += f"[Round {i + 1}]\n\n问：{old_q}\n\n答：{old_r}\n\n"
        prompt += f"[Round {len(pairs) + 1}]\n\n问：{query}\n\n答："
        return prompt

    def _build_chatglm1_prompt(self, history: Sequence[Dict[str, str]]) -> str:
        pairs, query = _history_to_pairs(history)
        pairs = pairs[-4:]
        if not pairs:
            return query
        prompt = ""
        for i, (old_q, old_r) in enumerate(pairs):
            prompt += f"[Round {i}]\n问：{old_q}\n答：{old_r}\n"
        prompt += f"[Round {len(pairs)}]\n问：{query}\n答："
        return prompt

    def _build_internlm2_prompt(self, history: Sequence[Dict[str, str]]) -> str:
        sys_p = self.system_prompt or "你是专业的心理咨询师，请以温暖、真诚、专业的态度回应来访者。"
        prompt = f"<s><|im_start|>system\n{sys_p}<|im_end|>\n"
        for m in history[-10:]:
            role = "user" if m["role"] == "user" else "assistant"
            prompt += f"<|im_start|>{role}\n{m['content']}<|im_end|>\n"
        prompt += "<|im_start|>assistant\n"
        return prompt

    def _build_baichuan_messages(self, history: Sequence[Dict[str, str]]) -> List[Dict[str, str]]:
        msgs: List[Dict[str, str]] = []
        for idx, m in enumerate(history[-10:]):
            c = m["content"]
            if idx == 0 and m["role"] == "user" and self.system_prompt:
                c = f"{self.system_prompt}\n{c}"
            msgs.append({"role": m["role"], "content": c})
        return msgs

    @torch.inference_mode()
    def _legacy_decode_loop(
        self,
        inputs: Dict[str, torch.Tensor],
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        repetition_penalty: float,
        eos_ids: Sequence[int],
    ) -> Tuple[List[int], bool]:
        """Version-agnostic KV-cache decoding loop using native model.prepare_inputs_for_generation + forward.
        Completely bypasses transformers >= 4.42 DynamicCache breaking changes in 2023 ChatGLM1/2 code!"""
        input_ids = inputs["input_ids"]
        prompt_len = int(input_ids.shape[1])
        cur_ids = input_ids
        past_key_values = None
        eos_set = {int(e) for e in eos_ids if e is not None}
        gen_ids: List[int] = []
        ended = False

        # Base module may be wrapped by PeftModel (chairchat_v1)
        prep_fn = self.model.prepare_inputs_for_generation
        # Keep any extra pre-computed kwargs (e.g. attention_mask/position_ids for chatglm1/2)
        model_kwargs: Dict[str, Any] = {k: v for k, v in inputs.items() if k != "input_ids"}

        for _ in range(max_new_tokens):
            if past_key_values is not None:
                model_kwargs["past_key_values"] = past_key_values
                model_kwargs["past"] = past_key_values  # ChatGLM-6B v1 uses `past` parameter name!
            if self.arch in ("chatglm2", "chairchat_v1"):
                model_kwargs["is_first_forward"] = past_key_values is None
            try:
                model_inputs = prep_fn(cur_ids, **model_kwargs)
            except TypeError:
                mk = {k: v for k, v in model_kwargs.items() if k not in ("past", "is_first_forward")}
                model_inputs = prep_fn(cur_ids, **mk)
            model_inputs["use_cache"] = True
            outputs = self.model(**model_inputs)
            logits = outputs.logits[:, -1, :].float()
            past_key_values = outputs.past_key_values

            # Repetition penalty over generated tokens (+ tail of prompt)
            if repetition_penalty and abs(repetition_penalty - 1.0) > 1e-5:
                seen = cur_ids[0, max(0, cur_ids.shape[1] - 256):].unique()
                score = logits[0, seen]
                logits[0, seen] = torch.where(score < 0, score * repetition_penalty, score / repetition_penalty)

            if temperature is not None and temperature > 1e-5:
                probs = torch.softmax(logits / float(temperature), dim=-1)
                if 0.0 < top_p < 1.0:
                    sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                    cum_probs = torch.cumsum(sorted_probs, dim=-1)
                    mask = cum_probs - sorted_probs > top_p
                    sorted_probs[mask] = 0.0
                    sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                    next_pos = torch.multinomial(sorted_probs, num_samples=1)
                    next_tok = sorted_idx.gather(-1, next_pos)
                else:
                    next_tok = torch.multinomial(probs, num_samples=1)
            else:
                next_tok = torch.argmax(logits, dim=-1, keepdim=True)

            tok_int = int(next_tok.item())
            if tok_int in eos_set:
                ended = True
                break
            gen_ids.append(tok_int)
            cur_ids = torch.cat([cur_ids, next_tok], dim=-1)
            if "attention_mask" in model_kwargs and model_kwargs["attention_mask"] is not None:
                am = model_kwargs["attention_mask"]
                if am.dim() == 2:
                    model_kwargs["attention_mask"] = torch.cat(
                        [am, torch.ones((am.shape[0], 1), device=am.device, dtype=am.dtype)], dim=-1
                    )
                else:
                    model_kwargs.pop("attention_mask", None)
            # Let ChatGLM1/2 recompute step position_ids from cur_ids + past inside prepare_inputs_for_generation
            model_kwargs.pop("position_ids", None)

        truncated = (not ended) and (len(gen_ids) >= max_new_tokens)
        return gen_ids, truncated

    @torch.inference_mode()
    def generate_one(
        self,
        history: Sequence[Dict[str, str]],
        max_new_tokens: int = 384,
        temperature: float = 0.2,
        top_p: float = 0.85,
        repetition_penalty: float = 1.05,
    ) -> Dict[str, Any]:
        t0 = time.monotonic()
        do_sample = temperature is not None and temperature > 1e-5
        raw_out = ""
        analysis = ""
        in_toks = 0
        out_toks = 0
        truncated = False

        if self.arch == "chairchat_v1":
            prompt = self._build_chairchat_v1_prompt(history)
            inputs = self.tokenizer([prompt], return_tensors="pt", add_special_tokens=False).to(self.device)
            in_toks = int(inputs["input_ids"].shape[1])
            gen_ids, truncated = self._legacy_decode_loop(
                inputs=inputs,
                max_new_tokens=max(max_new_tokens, 768),
                temperature=0.4,  # Exact paper312.pdf / inference_chair.py setting
                top_p=0.8,
                repetition_penalty=1.1,
                eos_ids=[self.tokenizer.eos_token_id],
            )
            out_toks = len(gen_ids)
            gen_txt = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
            full_txt = CHAIRCHAT_FORCED_PREFIX + gen_txt
            analysis, response = parse_chairchat_v1_output(full_txt)
            raw_out = full_txt

        elif self.arch == "chatglm1":
            prompt = self._build_chatglm1_prompt(history)
            inputs = self.tokenizer([prompt], return_tensors="pt").to(self.device)
            in_toks = int(inputs["input_ids"].shape[1])
            eos_list = [
                getattr(self.tokenizer, "eos_token_id", None),
                getattr(self.tokenizer, "eop_token_id", None),
                getattr(self.tokenizer, "end_token_id", None),
                130005,
            ]
            gen_ids, truncated = self._legacy_decode_loop(
                inputs=inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                eos_ids=[e for e in eos_list if e is not None],
            )
            out_toks = len(gen_ids)
            response = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            raw_out = response

        elif self.arch == "chatglm2":
            prompt = self._build_chatglm2_prompt(history)
            inputs = self.tokenizer([prompt], return_tensors="pt").to(self.device)
            in_toks = int(inputs["input_ids"].shape[1])
            gen_ids, truncated = self._legacy_decode_loop(
                inputs=inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                eos_ids=[self.tokenizer.eos_token_id],
            )
            out_toks = len(gen_ids)
            response = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            raw_out = response

        elif self.arch == "internlm2":
            prompt = self._build_internlm2_prompt(history)
            inputs = self.tokenizer([prompt], return_tensors="pt", add_special_tokens=False).to(self.device)
            in_toks = int(inputs["input_ids"].shape[1])
            eos_ids = [self.tokenizer.eos_token_id]
            im_end = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
            if isinstance(im_end, int) and im_end >= 0 and im_end not in eos_ids:
                eos_ids.append(im_end)
            gen_kwargs = {
                "max_new_tokens": max_new_tokens,
                "do_sample": do_sample,
                "top_p": top_p,
                "repetition_penalty": repetition_penalty,
                "eos_token_id": eos_ids,
                "pad_token_id": self.tokenizer.eos_token_id,
            }
            if do_sample:
                gen_kwargs["temperature"] = float(temperature)
            outputs = self.model.generate(**inputs, **gen_kwargs)
            gen_ids = outputs[0][in_toks:].tolist()
            out_toks = len(gen_ids)
            truncated = out_toks >= max_new_tokens and not any(e in gen_ids for e in eos_ids)
            response = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            response = response.replace("<|im_end|>", "").strip()
            raw_out = response

        elif self.arch == "baichuan":
            # Authentic CBT-LLM (Baichuan-7B) official Human/Assistant template from CBT-LLM README.md
            # Decoded via _legacy_decode_loop to bypass transformers 4.42 DynamicCache conflict!
            sys_line = self.system_prompt or "你是一名经验丰富的心理咨询师，专长于认知行为疗法, 以心理咨询师的身份回答以下问题。"
            lines = [sys_line]
            for m in history[-8:]:
                role_lbl = "Human" if m["role"] == "user" else "Assistant"
                lines.append(f"{role_lbl}: {m['content']}")
            prompt = "\n".join(lines) + "\nAssistant: "
            inputs = self.tokenizer([prompt], return_tensors="pt").to(self.device)
            in_toks = int(inputs["input_ids"].shape[1])
            gen_ids, truncated = self._legacy_decode_loop(
                inputs=inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                eos_ids=[self.tokenizer.eos_token_id],
            )
            out_toks = len(gen_ids)
            response = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            for stop_tok in ("\nHuman:", "\n来访者：", "\n求助者：", "\n用户："):
                if stop_tok in response:
                    response = response.split(stop_tok)[0].strip()
            raw_out = response

        lat = round(time.monotonic() - t0, 4)
        peak_gb = round(torch.cuda.max_memory_allocated(torch.device(self.device)) / (1024**3), 3)
        return {
            "response": response or "我听到了你的困扰，愿意继续听你慢慢说。",
            "raw_output": raw_out,
            "analysis": analysis,
            "truncated": truncated,
            "cost": {
                "model_calls": 1,
                "input_tokens": in_toks,
                "output_tokens": out_toks,
                "latency_seconds": lat,
                "peak_vram_gb": peak_gb,
            },
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=["chatglm1", "chatglm2", "chairchat_v1", "internlm2", "baichuan"], required=True)
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--adapter-path", type=str, default="")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--system-prompt", type=str, default="")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    runner = LegacyModelRunner(
        arch=args.arch,
        model_path=args.model_path,
        adapter_path=args.adapter_path,
        device=args.device,
        system_prompt=args.system_prompt,
    )

    if args.smoke_test:
        res = runner.generate_one(
            [{"role": "user", "content": "最近工作压力很大，每天晚上睡不着觉，觉得自己什么都做不好。"}],
            max_new_tokens=200,
            temperature=0.2,
        )
        print(json.dumps({"status": "ok", "arch": args.arch, "model": args.model_path, "sample": res["response"][:120], "cost": res["cost"]}, ensure_ascii=False), flush=True)
        return

    # Signal ready over stdout protocol
    print(json.dumps({"ready": True, "arch": args.arch}), flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        if req.get("cmd") == "shutdown":
            print(json.dumps({"bye": True}), flush=True)
            break
        if req.get("cmd") == "generate_batch":
            histories = req["histories"]
            max_new_tokens = int(req.get("max_new_tokens", 384))
            temperature = float(req.get("temperature", 0.2))
            top_p = float(req.get("top_p", 0.85))
            rep_pen = float(req.get("repetition_penalty", 1.05))
            outs = [
                runner.generate_one(h, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p, repetition_penalty=rep_pen)
                for h in histories
            ]
            print(json.dumps({"outputs": outs}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
