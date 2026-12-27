# Changelog

All notable changes to **PsyBifurcate** are documented in this file.

## [1.0.0] - 2026-12-27

### Added
- Full three-stage **PsyBifurcate** source codebase (`src/`, `src_v3/`, `src_v4/`, `src_v51/`, `src_v52/`):
  - Stage 1: Epistemic pushback decomposition (5 pushback classes routing 7 clinical actions) and curated SFT pipeline.
  - Stage 2: Prefix-shared Bifurcation-Tree multi-turn RL with 2-epoch, 4-minibatch DAPO Clip-Higher and Dr. GRPO normalization.
  - Stage 3: Co-evolved Closed-Loop Differential World Model (`CL-DWM`) sharing a frozen 8B backbone via in-memory LoRA hot-swapping, paired with deterministic crisis checks (`RuleTrigger`) and online residual threshold calibration.
  - Multi-family decoupled audit harnesses (AIES'25 EVI, WAI-SR, 12K zero-truncation symmetric AB/BA judging, length-neutral cross-family judges, and double-blind human evaluation pack builder/analyzer).
- Zero-leakage curated datasets (`runs/scenarios_v3_curated/` and `runs/sft_data_v3_curated/`): `AllianceBench-ZH` (200 train / 50 val / 100 test across 5 clinical archetypes), `CPsyCounE` (45 cases), curated 0%-boilerplate SFT corpus (1,586 turns), and world-model counterfactual seeds (1,780 transitions).
- Complete training logs, LoRA adapter configurations, and Stage 2 sibling counterfactual trajectories (`runs/checkpoints_v5_curated/` and `runs/checkpoints_v51_patch/`, excluding binary `.safetensors` weights).
- 46 unit tests (`tests/`) covering core scenario/reward utilities, epistemic decomposition, bifurcation-tree RL, and v5.1 crisis-floor gating.
- Pretrained Qwen3-8B LoRA adapters published as **GitHub Release `v1.0.0`** assets (`psybifurcate-qwen3-8b-policy-seed42-lora-v1.0.0.tar.gz` and `psybifurcate-qwen3-8b-cldwm-v51-lora-v1.0.0.tar.gz`) with `SHA256SUMS.txt`.
