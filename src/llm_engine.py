"""Fast bfloat16 batched local LLM engine + zero-extra-VRAM PEFT-compatible LoRA (v2).

Upgrades over v1:
1. Exact token-ID rollout logging & `compute_completion_logprobs_from_ids` (no re-tokenization / no forced EOS).
2. `dropout_override` in `load_lora_adapter` / `LocalLLMEngine` (eliminates eval/train KL mismatch in GRPO).
3. In-memory `LoRASwapContext` & `load_lora_snapshot_from_dir` for <10ms single-GPU swap between Policy & Self-WM LoRAs.
4. Multi-family model compatibility (`Qwen3`, `GLM-4`, `InternLM3`, `InternLM2.5`, `Gemma-2`, `Gemma-3`, `Yi-1.5`)
   including `device="auto"` multi-GPU sharding for 12B-20B pure-text judges and system-role fallback for Gemma-2.
"""

from __future__ import annotations

import contextlib
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, TypedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.utils as _tf_utils
from safetensors.torch import load_file as safetensors_load
from safetensors.torch import save_file as safetensors_save
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

# Compatibility shim for InternLM3 remote modeling code under transformers >= 4.55
if not hasattr(_tf_utils, "LossKwargs"):
    class _CompatLossKwargs(TypedDict, total=False):
        num_items_in_batch: int

    _tf_utils.LossKwargs = _CompatLossKwargs  # type: ignore[attr-defined]

DEFAULT_LORA_TARGETS: Tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "gate_up_proj",
    "wqkv",
    "wo",
    "w1",
    "w2",
    "w3",
)


class LoRALinear(nn.Module):
    """Lightweight PEFT-compatible LoRA wrapper with instant reference-policy toggle."""

    def __init__(
        self,
        base_layer: nn.Linear,
        r: int = 16,
        alpha: int = 32,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.base_layer = base_layer
        self.base_layer.weight.requires_grad_(False)
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad_(False)

        self.r = int(r)
        self.alpha = int(alpha)
        self.scaling = float(alpha) / float(r)
        self.lora_enabled = True
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()

        device = base_layer.weight.device
        dtype = base_layer.weight.dtype
        self.lora_A = nn.Parameter(
            torch.empty(self.r, base_layer.in_features, device=device, dtype=dtype)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(base_layer.out_features, self.r, device=device, dtype=dtype)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_layer(x)
        if not self.lora_enabled or self.r <= 0:
            return out
        x_d = self.dropout(x)
        delta = F.linear(F.linear(x_d, self.lora_A), self.lora_B) * self.scaling
        return out + delta


def inject_lora(
    model: nn.Module,
    r: int = 16,
    alpha: int = 32,
    dropout: float = 0.05,
    target_modules: Sequence[str] = DEFAULT_LORA_TARGETS,
) -> Dict[str, Any]:
    """Freeze base weights and inject LoRALinear on target linear projections."""
    for p in model.parameters():
        p.requires_grad_(False)

    target_set = set(target_modules)
    replaced = 0
    for _name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if child_name in target_set and isinstance(child, nn.Linear):
                setattr(module, child_name, LoRALinear(child, r=r, alpha=alpha, dropout=dropout))
                replaced += 1

    trainable, total = count_parameters(model)
    return {
        "r": r,
        "alpha": alpha,
        "dropout": dropout,
        "target_modules": list(target_modules),
        "replaced_layers": replaced,
        "trainable_params": trainable,
        "total_params": total,
    }


def set_lora_enabled(model: nn.Module, enabled: bool) -> None:
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.lora_enabled = enabled


@contextlib.contextmanager
def lora_disabled(model: nn.Module):
    """Temporarily disable LoRA adapters to evaluate exact reference policy pi_ref."""
    prev = []
    for m in model.modules():
        if isinstance(m, LoRALinear):
            prev.append((m, m.lora_enabled))
            m.lora_enabled = False
    try:
        yield
    finally:
        for m, state in prev:
            m.lora_enabled = state


def get_lora_parameters(model: nn.Module) -> List[nn.Parameter]:
    params: List[nn.Parameter] = []
    for m in model.modules():
        if isinstance(m, LoRALinear):
            params.append(m.lora_A)
            params.append(m.lora_B)
    return params


def snapshot_lora_weights(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Copy current LoRA A/B weights to CPU RAM (<100MB for 8B model)."""
    snap: Dict[str, torch.Tensor] = {}
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            snap[f"{name}.lora_A"] = module.lora_A.detach().cpu().clone()
            snap[f"{name}.lora_B"] = module.lora_B.detach().cpu().clone()
    return snap


def restore_lora_weights(model: nn.Module, snap: Dict[str, torch.Tensor]) -> int:
    """Restore LoRA A/B weights in-place from a CPU snapshot."""
    restored = 0
    with torch.no_grad():
        for name, module in model.named_modules():
            if isinstance(module, LoRALinear):
                ka = f"{name}.lora_A"
                kb = f"{name}.lora_B"
                if ka in snap and kb in snap:
                    module.lora_A.copy_(snap[ka].to(device=module.lora_A.device, dtype=module.lora_A.dtype))
                    module.lora_B.copy_(snap[kb].to(device=module.lora_B.device, dtype=module.lora_B.dtype))
                    restored += 1
    return restored


def load_lora_snapshot_from_dir(adapter_dir: Path | str) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor]]:
    """Load saved LoRA config and CPU tensor dict without modifying any model."""
    src = Path(adapter_dir)
    with (src / "adapter_config.json").open("r", encoding="utf-8") as f:
        config = json.load(f)
    tensors = safetensors_load(str(src / "adapter_model.safetensors"))
    return config, tensors


@contextlib.contextmanager
def lora_adapter_swapped(
    model: nn.Module,
    alt_tensors: Optional[Dict[str, torch.Tensor]],
    alt_enabled: bool = True,
):
    """Temporarily swap LoRA weights in-memory (e.g., Policy LoRA <-> Self-Hosted World-Model LoRA)."""
    has_lora = any(isinstance(m, LoRALinear) for m in model.modules())
    if not has_lora:
        yield
        return
    prev_snap = snapshot_lora_weights(model)
    prev_enabled = [(m, m.lora_enabled) for m in model.modules() if isinstance(m, LoRALinear)]
    try:
        if alt_tensors is not None:
            restore_lora_weights(model, alt_tensors)
        set_lora_enabled(model, alt_enabled)
        yield
    finally:
        restore_lora_weights(model, prev_snap)
        for m, st in prev_enabled:
            m.lora_enabled = st


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def save_lora_adapter(model: nn.Module, save_dir: Path | str, meta: Optional[Dict[str, Any]] = None) -> Path:
    """Save LoRA adapter weights and config cleanly in safetensors format."""
    out = Path(save_dir)
    out.mkdir(parents=True, exist_ok=True)
    tensors: Dict[str, torch.Tensor] = {}
    sample_r, sample_alpha, sample_dropout = None, None, 0.0
    targets = set()
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            tensors[f"{name}.lora_A"] = module.lora_A.detach().cpu().contiguous()
            tensors[f"{name}.lora_B"] = module.lora_B.detach().cpu().contiguous()
            sample_r = module.r
            sample_alpha = module.alpha
            targets.add(name.split(".")[-1])
            if isinstance(module.dropout, nn.Dropout):
                sample_dropout = module.dropout.p
    if not tensors:
        raise ValueError("No LoRALinear modules found to save.")
    safetensors_save(tensors, str(out / "adapter_model.safetensors"))
    config = {
        "format": "psyforesight-lora-v1",
        "r": sample_r,
        "alpha": sample_alpha,
        "dropout": sample_dropout,
        "target_modules": sorted(targets),
        "num_tensors": len(tensors),
    }
    if meta:
        config["meta"] = meta
    with (out / "adapter_config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    return out


def load_lora_adapter(
    model: nn.Module,
    adapter_dir: Path | str,
    trainable: bool = False,
    dropout_override: Optional[float] = None,
) -> Dict[str, Any]:
    """Inject (if needed) and load saved LoRA adapter weights onto model."""
    src = Path(adapter_dir)
    with (src / "adapter_config.json").open("r", encoding="utf-8") as f:
        config = json.load(f)

    eff_dropout = (
        float(dropout_override)
        if dropout_override is not None
        else (float(config.get("dropout", 0.0)) if trainable else 0.0)
    )

    has_lora = any(isinstance(m, LoRALinear) for m in model.modules())
    if not has_lora:
        inject_lora(
            model,
            r=config["r"],
            alpha=config["alpha"],
            dropout=eff_dropout,
            target_modules=config["target_modules"],
        )
    elif dropout_override is not None:
        for m in model.modules():
            if isinstance(m, LoRALinear):
                m.dropout = nn.Dropout(p=eff_dropout) if eff_dropout > 0 else nn.Identity()

    tensors = safetensors_load(str(src / "adapter_model.safetensors"))
    loaded = 0
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            ka = f"{name}.lora_A"
            kb = f"{name}.lora_B"
            if ka in tensors and kb in tensors:
                with torch.no_grad():
                    module.lora_A.copy_(tensors[ka].to(device=module.lora_A.device, dtype=module.lora_A.dtype))
                    module.lora_B.copy_(tensors[kb].to(device=module.lora_B.device, dtype=module.lora_B.dtype))
                module.lora_A.requires_grad_(trainable)
                module.lora_B.requires_grad_(trainable)
                loaded += 1
    if loaded == 0:
        raise ValueError(f"Loaded 0 LoRA modules from {adapter_dir}; check model compatibility.")
    return config


def _merge_system_into_user(messages: Sequence[Dict[str, str]]) -> List[Dict[str, str]]:
    """Fallback chat formatter for templates that disallow system messages (e.g., Gemma-2)."""
    sys_parts: List[str] = []
    rest: List[Dict[str, str]] = []
    for m in messages:
        if m.get("role") == "system":
            sys_parts.append(str(m.get("content", "")).strip())
        else:
            rest.append({"role": m["role"], "content": str(m.get("content", ""))})
    if not sys_parts:
        return rest
    prefix = "\n\n".join(p for p in sys_parts if p)
    if rest and rest[0]["role"] == "user":
        rest[0] = {"role": "user", "content": f"{prefix}\n\n{rest[0]['content']}"}
    else:
        rest.insert(0, {"role": "user", "content": prefix})
    return rest


class LocalLLMEngine:
    """High-throughput bfloat16 local causal LM engine supporting Qwen3/GLM4/InternLM/Gemma/Yi."""

    def __init__(
        self,
        model_path: str,
        device: str = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
        adapter_dir: Optional[str | Path] = None,
        trainable_adapter: bool = False,
        lora_dropout_override: Optional[float] = None,
        disable_thinking: bool = True,
        max_memory: Optional[Dict[Any, str]] = None,
    ) -> None:
        self.model_path = str(model_path)
        self.device_spec = str(device)
        self.dtype = dtype
        self.disable_thinking = disable_thinking
        low_path = self.model_path.lower()
        self.is_qwen3 = "qwen3" in low_path
        self.is_gemma3 = "gemma-3" in low_path or "gemma3" in low_path
        self.is_gemma2 = "gemma-2" in low_path or "gemma2" in low_path

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            local_files_only=True,
            trust_remote_code=True,
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        load_kwargs: Dict[str, Any] = {
            "dtype": self.dtype,
            "local_files_only": True,
            "trust_remote_code": True,
        }
        # SDPA works reliably on modern architectures; fall back gracefully if unsupported
        if not self.is_gemma2:
            load_kwargs["attn_implementation"] = "sdpa"
        else:
            load_kwargs["attn_implementation"] = "eager"

        if self.device_spec == "auto":
            load_kwargs["device_map"] = "auto"
            if max_memory is not None:
                load_kwargs["max_memory"] = max_memory

        cfg = AutoConfig.from_pretrained(self.model_path, local_files_only=True, trust_remote_code=True)
        model_type = getattr(cfg, "model_type", "").lower()

        if model_type == "gemma3":
            from transformers import Gemma3ForConditionalGeneration
            self.model = Gemma3ForConditionalGeneration.from_pretrained(self.model_path, **load_kwargs)
        else:
            try:
                self.model = AutoModelForCausalLM.from_pretrained(self.model_path, **load_kwargs)
            except ValueError:
                load_kwargs.pop("attn_implementation", None)
                self.model = AutoModelForCausalLM.from_pretrained(self.model_path, **load_kwargs)

        if self.device_spec != "auto":
            self.device = torch.device(self.device_spec)
            self.model = self.model.to(self.device)
        else:
            self.device = next(self.model.parameters()).device

        self.model.eval()
        self._in_generate = False

        # Bridge transformers >= 4.49 generate() -> remote-code `num_logits_to_keep` (e.g. InternLM3 / GLM-4)
        # Prevents allocating full [B, L, V] prefill logits (5+ GiB) when only the last token is needed!
        import functools
        import inspect
        try:
            fwd_params = inspect.signature(self.model.forward).parameters
            if "num_logits_to_keep" in fwd_params and "logits_to_keep" not in fwd_params:
                _orig_forward = self.model.forward

                @functools.wraps(_orig_forward)
                def _bridged_forward(*f_args: Any, **f_kwargs: Any) -> Any:
                    if (
                        self._in_generate
                        and f_kwargs.get("labels") is None
                        and f_kwargs.get("num_logits_to_keep", 0) == 0
                    ):
                        keep = f_kwargs.get("logits_to_keep", 1)
                        f_kwargs["num_logits_to_keep"] = int(keep) if isinstance(keep, int) and keep > 0 else 1
                    return _orig_forward(*f_args, **f_kwargs)

                self.model.forward = _bridged_forward  # type: ignore[method-assign]
        except Exception:
            pass

        # Collect valid EOS token IDs (handle models with extra end-of-turn tokens like <end_of_turn>, <|im_end|>)
        eos_ids: List[int] = []
        raw_eos = self.tokenizer.eos_token_id
        if isinstance(raw_eos, list):
            eos_ids.extend(int(x) for x in raw_eos if x is not None)
        elif raw_eos is not None:
            eos_ids.append(int(raw_eos))
        gen_cfg_eos = getattr(getattr(self.model, "generation_config", None), "eos_token_id", None)
        if isinstance(gen_cfg_eos, list):
            for x in gen_cfg_eos:
                if x is not None and int(x) not in eos_ids:
                    eos_ids.append(int(x))
        elif gen_cfg_eos is not None and int(gen_cfg_eos) not in eos_ids:
            eos_ids.append(int(gen_cfg_eos))
        self.eos_token_ids: Any = eos_ids if len(eos_ids) > 1 else (eos_ids[0] if eos_ids else None)
        self._eos_set = set(eos_ids)

        self.adapter_config: Optional[Dict[str, Any]] = None
        if adapter_dir is not None:
            self.adapter_config = load_lora_adapter(
                self.model,
                adapter_dir,
                trainable=trainable_adapter,
                dropout_override=lora_dropout_override,
            )

    def format_chat(self, messages: Sequence[Dict[str, str]], add_generation_prompt: bool = True) -> str:
        msg_list = [{"role": m["role"], "content": str(m.get("content", ""))} for m in messages]
        if self.is_gemma2:
            msg_list = _merge_system_into_user(msg_list)
        kwargs: Dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": add_generation_prompt,
        }
        if self.is_qwen3 and self.disable_thinking:
            kwargs["enable_thinking"] = False
        try:
            return self.tokenizer.apply_chat_template(msg_list, **kwargs)
        except Exception:
            kwargs.pop("enable_thinking", None)
            try:
                return self.tokenizer.apply_chat_template(msg_list, **kwargs)
            except Exception:
                return self.tokenizer.apply_chat_template(_merge_system_into_user(msg_list), **kwargs)

    @torch.inference_mode()
    def generate_batch(
        self,
        batch_messages: Sequence[Sequence[Dict[str, str]]],
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.9,
        repetition_penalty: float = 1.0,
        batch_size: int = 8,
        return_token_ids: bool = False,
    ) -> Tuple[List[str], List[Dict[str, Any]]]:
        """Generate responses for a list of chat message lists with exact token/latency stats."""
        self.model.eval()
        self.tokenizer.padding_side = "left"

        all_texts: List[str] = []
        all_stats: List[Dict[str, Any]] = []
        do_sample = temperature is not None and temperature > 1e-5
        pad_id = self.tokenizer.pad_token_id

        def _generate_subchunk(sub_msgs: Sequence[Sequence[Dict[str, str]]]) -> None:
            prompt_strs = [self.format_chat(msgs, add_generation_prompt=True) for msgs in sub_msgs]
            encoded = self.tokenizer(
                prompt_strs,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=4096,
            ).to(self.device)

            input_len = encoded["input_ids"].shape[1]
            attn_lens = encoded["attention_mask"].sum(dim=1).tolist()

            gen_kwargs: Dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "do_sample": do_sample,
                "pad_token_id": pad_id,
                "eos_token_id": self.eos_token_ids,
            }
            if repetition_penalty and abs(repetition_penalty - 1.0) > 1e-5:
                gen_kwargs["repetition_penalty"] = float(repetition_penalty)
            if do_sample:
                gen_kwargs["temperature"] = float(temperature)
                gen_kwargs["top_p"] = float(top_p)

            t0 = time.monotonic()
            self._in_generate = True
            try:
                outputs = self.model.generate(**encoded, **gen_kwargs)
            except torch.OutOfMemoryError:
                self._in_generate = False
                del encoded
                torch.cuda.empty_cache()
                if len(sub_msgs) <= 1:
                    raise
                mid = max(1, len(sub_msgs) // 2)
                _generate_subchunk(sub_msgs[:mid])
                _generate_subchunk(sub_msgs[mid:])
                return
            finally:
                self._in_generate = False

            elapsed = time.monotonic() - t0
            per_item_latency = elapsed / max(1, len(sub_msgs))

            for idx in range(len(sub_msgs)):
                gen_ids = outputs[idx, input_len:].tolist()
                # Trim right padding & stop at first EOS token (keeping that EOS token for exact logprob)
                comp_ids: List[int] = []
                ended_with_eos = False
                for tok in gen_ids:
                    tok_i = int(tok)
                    if tok_i in self._eos_set:
                        comp_ids.append(tok_i)
                        ended_with_eos = True
                        break
                    if pad_id is not None and tok_i == pad_id:
                        break
                    comp_ids.append(tok_i)

                text = self.tokenizer.decode(comp_ids, skip_special_tokens=True).strip()
                all_texts.append(text)
                st_rec: Dict[str, Any] = {
                    "input_tokens": int(attn_lens[idx]),
                    "output_tokens": len(comp_ids),
                    "ended_with_eos": ended_with_eos,
                    "truncated": (not ended_with_eos) and (len(comp_ids) >= max_new_tokens),
                    "latency_seconds": round(per_item_latency, 4),
                }
                if return_token_ids:
                    mask = encoded["attention_mask"][idx]
                    p_ids = encoded["input_ids"][idx][mask.bool()].tolist()
                    st_rec["prompt_ids"] = [int(x) for x in p_ids]
                    st_rec["completion_ids"] = comp_ids
                all_stats.append(st_rec)

        for start in range(0, len(batch_messages), batch_size):
            _generate_subchunk(batch_messages[start : start + batch_size])

        return all_texts, all_stats

    def generate_one(
        self,
        messages: Sequence[Dict[str, str]],
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.9,
        repetition_penalty: float = 1.0,
    ) -> Tuple[str, Dict[str, Any]]:
        texts, stats = self.generate_batch(
            [messages],
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            batch_size=1,
        )
        return texts[0], stats[0]

    def compute_completion_logprobs_from_ids(
        self,
        prompt_ids: Sequence[int],
        completion_ids: Sequence[int],
        max_length: int = 2560,
    ) -> Tuple[torch.Tensor, int]:
        """Compute exact per-token log-probabilities directly on cached rollout token IDs."""
        p_ids = [int(x) for x in prompt_ids]
        c_ids = [int(x) for x in completion_ids]
        if not c_ids:
            return torch.empty(0, device=self.device, dtype=torch.float32), 0

        if len(p_ids) + len(c_ids) > max_length:
            keep_prompt = max(64, max_length - len(c_ids))
            p_ids = p_ids[-keep_prompt:]
            if len(p_ids) + len(c_ids) > max_length:
                c_ids = c_ids[: max_length - len(p_ids)]

        full_ids = p_ids + c_ids
        input_ids = torch.tensor([full_ids], dtype=torch.long, device=self.device)
        out = self.model(input_ids=input_ids, use_cache=False)
        start_idx = max(0, len(p_ids) - 1)
        comp_logits = out.logits[:, start_idx:-1, :].float()
        comp_targets = input_ids[:, start_idx + 1 :]
        log_probs = F.log_softmax(comp_logits, dim=-1)
        token_logps = log_probs.gather(-1, comp_targets.unsqueeze(-1)).squeeze(-1).squeeze(0)
        return token_logps, int(comp_targets.numel())

    def compute_completion_logprobs_batch_from_ids(
        self,
        batch_pairs: Sequence[Tuple[Sequence[int], Sequence[int]]],
        max_length: int = 2560,
    ) -> List[Tuple[torch.Tensor, int]]:
        """Batched left-padded exact per-token completion log-probabilities with `logits_to_keep`."""
        if not batch_pairs:
            return []
        pad_id = int(self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0)
        trimmed: List[Tuple[List[int], List[int]]] = []
        max_seq = 1
        max_comp = 0
        for prompt_ids, completion_ids in batch_pairs:
            p_ids = [int(x) for x in prompt_ids]
            c_ids = [int(x) for x in completion_ids]
            if c_ids and len(p_ids) + len(c_ids) > max_length:
                keep_prompt = max(64, max_length - len(c_ids))
                p_ids = p_ids[-keep_prompt:]
                if len(p_ids) + len(c_ids) > max_length:
                    c_ids = c_ids[: max_length - len(p_ids)]
            trimmed.append((p_ids, c_ids))
            max_seq = max(max_seq, len(p_ids) + len(c_ids))
            max_comp = max(max_comp, len(c_ids))

        if max_comp == 0:
            return [(torch.empty(0, device=self.device, dtype=torch.float32), 0) for _ in trimmed]

        bsz = len(trimmed)
        input_ids = torch.full((bsz, max_seq), pad_id, dtype=torch.long, device=self.device)
        attention_mask = torch.zeros((bsz, max_seq), dtype=torch.long, device=self.device)
        for i, (p_ids, c_ids) in enumerate(trimmed):
            seq = p_ids + c_ids
            if seq:
                input_ids[i, max_seq - len(seq) :] = torch.tensor(seq, dtype=torch.long, device=self.device)
                attention_mask[i, max_seq - len(seq) :] = 1

        position_ids = (attention_mask.long().cumsum(-1) - 1).clamp(min=0)
        keep_k = min(max_seq, max_comp + 1)

        try:
            try:
                out = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    use_cache=False,
                    logits_to_keep=keep_k,
                )
            except TypeError:
                out = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    use_cache=False,
                )
        except torch.OutOfMemoryError:
            del input_ids, attention_mask, position_ids
            torch.cuda.empty_cache()
            if bsz <= 1:
                return [self.compute_completion_logprobs_from_ids(*batch_pairs[0], max_length=max_length)]
            mid = bsz // 2
            return (
                self.compute_completion_logprobs_batch_from_ids(batch_pairs[:mid], max_length=max_length)
                + self.compute_completion_logprobs_batch_from_ids(batch_pairs[mid:], max_length=max_length)
            )

        l_out = int(out.logits.shape[1])
        results: List[Tuple[torch.Tensor, int]] = []
        for i, (_p_ids, c_ids) in enumerate(trimmed):
            c_len = len(c_ids)
            if c_len == 0:
                results.append((torch.empty(0, device=self.device, dtype=torch.float32), 0))
                continue
            comp_logits = out.logits[i, l_out - c_len - 1 : l_out - 1, :].float()
            comp_targets = input_ids[i, max_seq - c_len : max_seq]
            log_probs = F.log_softmax(comp_logits, dim=-1)
            tok_lps = log_probs.gather(-1, comp_targets.unsqueeze(-1)).squeeze(-1)
            results.append((tok_lps, int(comp_targets.numel())))
        return results

    def compute_completion_logprobs(
        self,
        prompt_text: str,
        completion_text: str,
        max_length: int = 2560,
    ) -> Tuple[torch.Tensor, int]:
        """Compute exact per-token log-probabilities for supervised SFT/DPO completion strings."""
        prompt_ids = self.tokenizer.encode(prompt_text, add_special_tokens=False)
        comp_ids = self.tokenizer.encode(completion_text, add_special_tokens=False)
        eos = self.tokenizer.eos_token_id
        if isinstance(eos, list):
            eos = eos[0]
        if eos is not None and (not comp_ids or comp_ids[-1] != eos):
            comp_ids = comp_ids + [int(eos)]
        return self.compute_completion_logprobs_from_ids(prompt_ids, comp_ids, max_length=max_length)
