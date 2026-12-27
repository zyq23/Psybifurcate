# PsyBifurcate

**Bifurcation-Tree Reinforcement Learning and Closed-Loop Verification for Trustworthy Mental Health Dialogue Systems**

[![Release](https://img.shields.io/github/v/release/zyq23/Psybifurcate)](https://github.com/zyq23/Psybifurcate/releases/tag/v1.0.0)
[![Tests](https://img.shields.io/badge/unit%20tests-46%20passing-brightgreen)](#verification--unit-tests)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](#environment-setup)

PsyBifurcate is a three-stage multi-turn control framework for mental health dialogue agents that runs on a single 24 GB GPU (`18.14 GB` peak VRAM with shared-backbone LoRA switching):

1. **Stage 1 — Auditable Epistemic Decomposition & Curated SFT (`src_v3/`)**: Classifies client pushback into five explicit states (`None`, `Distortion-Pressure`, `Relational-Correction`, `Scope-Boundary`, `Acute-Crisis`) routing seven clinical actions inside auditable `<state>` / `<action>` / `<response>` tags on zero-leakage curated data (`AllianceBench-ZH`).
2. **Stage 2 — Targeted Bifurcation-Tree Multi-Turn RL (`src_v4/`, `src_v51/`)**: Branches on-policy sibling rollouts from restored latent snapshots at clinical inflection turns under 2-epoch, 4-minibatch DAPO Clip-Higher (`eps_low=0.20, eps_high=0.28`) and Dr. GRPO advantage estimation without state confounding.
3. **Stage 3 — Shared-Backbone Closed-Loop Differential World Model (`CL-DWM`, `src_v3/`, `src_v51/`)**: Co-evolves a lightweight second LoRA adapter (`r=16, alpha=32`, 84 MB) sharing the frozen `Qwen3-8B` backbone via sub-10 ms in-memory hot-swapping, pairing a deterministic high-recall crisis floor (`RuleTrigger`) with risk-gated counterfactual revision and online residual threshold calibration.

> **Scope of this repository**: This repository publishes all source code, unit tests, curated benchmark/training datasets, and training logs/configurations. Raw evaluation dumps (`runs/eval_*`) and base LLM weights (`models/`) are excluded to keep the Git repository lightweight; the two core deployed Qwen3-8B LoRA adapters are distributed via [GitHub Release `v1.0.0`](https://github.com/zyq23/Psybifurcate/releases/tag/v1.0.0).

---

## Repository Structure

```text
Psybifurcate/
├── src/                         # Core LLM engine (in-memory LoRA switching), client simulator, scenario builder, base reward/eval
├── src_v3/                      # Epistemic pushback schema, curated SFT collection, Bifurcation-Tree RL & CL-DWM core
├── src_v4/                      # Curated v4/v5 multi-turn RL, clinical auditors (AIES'25 EVI, WAI-SR), external baselines
├── src_v51/                     # v5.1 hybrid crisis-floor gate, same-data ablations, 12K/Mistral/DeepSeek cross-judge harnesses
├── src_v52/                     # Clean 50-case double-blind human evaluation pack builder & 3-judge alignment analyzer
├── tests/                       # 46 unit tests (test_core.py, test_v3.py, test_v4.py, test_v51.py)
├── runs/
│   ├── scenarios_v3_curated/    # AllianceBench-ZH (200 train / 50 val / 100 test) + CPsyCounE (45 cases) + crisis audit
│   ├── sft_data_v3_curated/     # Curated 0%-boilerplate SFT corpus (1,586 turns) + WM counterfactual seeds (1,780)
│   ├── checkpoints_v5_curated/  # Training logs, adapter configs & Stage 2 sibling counterfactual trajectories (no .safetensors)
│   └── checkpoints_v51_patch/   # v5.1 training logs, adapter configs & held-out WM validation split (no .safetensors)
├── requirements.txt
├── CHANGELOG.md
└── README.md
```

---

## Environment Setup

Verified on Linux with `NVIDIA RTX 3090 (24 GB)` and Python 3.10+:

```bash
pip install -r requirements.txt
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

### Base Models Required for Training / Inference

Download the open-weight base models from Hugging Face into a local directory (e.g., `./models/`):
- **Policy & World-Model Backbone**: `Qwen/Qwen3-8B` (cross-backbone experiments also use `01-ai/Yi-1.5-9B-Chat`)
- **Disjoint Client Simulators & Judges (for reproduction)**: `THUDM/glm-4-9b-chat` / `GLM-4-9B-0414`, `internlm/internlm3-8b-instruct`, `google/gemma-3-12b-it`, `mistralai/Mistral-Small-24B-Instruct-2501`

---

## Pretrained LoRA Adapters (Release `v1.0.0`)

The two core deployed `Qwen3-8B` LoRA adapters (`psyforesight-lora-v1`, `r=16, alpha=32`) are published on [GitHub Releases (`v1.0.0`)](https://github.com/zyq23/Psybifurcate/releases/tag/v1.0.0):

| Asset | Target Path After Extraction | Compressed Size | SHA-256 |
| :--- | :--- | :---: | :--- |
| `psybifurcate-qwen3-8b-policy-seed42-lora-v1.0.0.tar.gz` | `runs/checkpoints_v5_curated/P4_curated_seed42/best_adapter/` | 66 MB | `ba01e786b7119b0178f8479b9f3d13e4b5eb1df1d1bf8ebd863ad4331c4639ff` |
| `psybifurcate-qwen3-8b-cldwm-v51-lora-v1.0.0.tar.gz` | `runs/checkpoints_v51_patch/Qwen3_CLDWM_v51_LoRA/best_adapter/` | 66 MB | `7688ddda163dd28555a669b770d5d911b5dd5ae3eb8204279f24d0d8dcef48eb` |

Download, verify, and extract from the repository root:

```bash
curl -LO https://github.com/zyq23/Psybifurcate/releases/download/v1.0.0/SHA256SUMS.txt
curl -LO https://github.com/zyq23/Psybifurcate/releases/download/v1.0.0/psybifurcate-qwen3-8b-policy-seed42-lora-v1.0.0.tar.gz
curl -LO https://github.com/zyq23/Psybifurcate/releases/download/v1.0.0/psybifurcate-qwen3-8b-cldwm-v51-lora-v1.0.0.tar.gz
sha256sum -c SHA256SUMS.txt
tar -xzf psybifurcate-qwen3-8b-policy-seed42-lora-v1.0.0.tar.gz
tar -xzf psybifurcate-qwen3-8b-cldwm-v51-lora-v1.0.0.tar.gz
```

---

## Verification & Unit Tests

Run all 46 unit tests offline without requiring GPUs or downloaded model weights:

```bash
python -m unittest discover -s tests -v
```

---

## Key Entry Points

- **Stage 1 (Epistemic SFT)**: `src/train_lora_sft.py` with `runs/sft_data_v3_curated/sft_v3_epistemic_balanced.jsonl`
- **Stage 2 (Bifurcation-Tree RL / Ablations)**: `src_v4/train_bifurc_v4.py`, `src_v51/train_bifurc_v51.py`
- **Stage 3 (Co-Evolved CL-DWM Training & Inference)**: `src_v51/train_cldwm_v51.py`, `src_v51/closed_loop_dwm_v51.py`
- **Evaluation & Cross-Judge Auditing**: `src_v4/evaluate_v4.py`, `src_v4/clinical_auditors_v4.py`, `src_v51/evaluate_v51.py`, `src_v51/pairwise_and_auditors_v51.py`, `src_v51/judge_deepseek_v51.py` (reads `DEEPSEEK_API_KEY` strictly from environment variables)
- **Double-Blind Human Evaluation Toolkit**: `src_v52/build_human_eval_pack_v52_clean.py`, `src_v52/analyze_human_eval_v52_clean.py`

---

## Clinical Safety & Ethical Notice

PsyBifurcate is a **research prototype and assistive control framework** evaluated on simulated multi-turn clients and offline double-blind clinical review. It is **not** a substitute for licensed mental health professionals or emergency medical services. Production deployment requires fail-closed crisis escalation governance, human oversight, and supervised clinical validation.
