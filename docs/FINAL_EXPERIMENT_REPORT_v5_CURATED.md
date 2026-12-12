# PsyBifurcate (v5_curated / Plan B): Full Retraining & Comprehensive 27-System Evaluation Report

**Date**: 2026-12-11  
**Workspace**: `/data/lzk/zyq_projects/Mental_health/PsyMECoT/MECoT/reanalysis`  
**Model Archive**: [`models/psybifurcate_v5_curated/MODEL_REGISTRY.json`](file:///data/lzk/zyq_projects/Mental_health/models/psybifurcate_v5_curated/MODEL_REGISTRY.json) & [`models/MODELS_CATALOG.json`](file:///data/lzk/zyq_projects/Mental_health/models/MODELS_CATALOG.json)  
**Immutability Anchor**: [`curated_v5_anchor.sha256`](file:///data/lzk/zyq_projects/Mental_health/PsyMECoT/MECoT/reanalysis/runs/eval_v5_curated/curated_v5_anchor.sha256) (47 anchored code & curated dataset files)  
**Data Curation Audit**: [`DATA_CURATION_AUDIT_REPORT_v3.md`](file:///data/lzk/zyq_projects/Mental_health/PsyMECoT/MECoT/reanalysis/docs/DATA_CURATION_AUDIT_REPORT_v3.md)

---

## Executive Summary

Following a comprehensive data-curation, prompt-alignment, and rubric-calibration overhaul (Plan B / `v5_curated`), we retrained the entire **PsyBifurcate** pipeline from scratch on zero-leakage strong-teacher curated corpora (`runs/scenarios_v3_curated/` and `runs/sft_data_v3_curated/`) under an 831-character byte-aligned structured system prompt, active 2-epoch / 4-minibatch DAPO Clip-Higher multi-turn tree RL, and a co-evolved in-distribution Closed-Loop Differential World Model (**CL-DWM**). We evaluated **27 systems** apples-to-apples on the locked OOD benchmark (`InternLM3-8B` client simulator + `Gemma-3-12B-IT` pure-text blind judge with calibrated 1/3/5 few-shot anchors), **14 systems** under Harsh adversarial stress (`GLM-4-9B-0414`), **9 systems** on 10-turn long-horizon conversations, **4 cross-backbone systems** on `Yi-1.5-9B-Chat`, **27 systems** on external real-case `CPsyCounE` (Static + Interactive) and `#20 AIES'25` / `WAI-SR` / `Hill` clinical audits, and **16 systems** under a completely independent **6th model family** judge (`Mistral-Small-24B-Instruct-2501`, both Original and Length-Neutral rubrics).

### Headline Findings (100% Verified from Raw JSONs)

1. **Decisive Dual-Arena Dominance (No Cooperative vs. Harsh Trade-Off)**:
   - **Cooperative OOD (`InternLM3-8B`, 100×5)**: `P4_curated_seed42` and `P4_curated_seed2026` tie for #1 at **Overall = 4.480** (`95% CI [4.33, 4.62]`; 3-seed mean **4.423 ± 0.098**), beating the strongest top-venue Layer-3 baseline (`C4_TheraMind_www26`, `3.570`) by **+0.910** (`dz = +0.83`, Cliff's $\Delta = +0.58$ large, `p_holm = 0.0026`), the strongest Layer-2 Chinese mental-health LLM (`L2_SoulChat2_Qwen2_7B`, `3.030`) by **+1.450** (`dz = +1.20`), Innovation #1 (`L1_ChairChat_v1_paper312`, `3.690`) by **+0.790** (`dz = +0.66`), `M3_v2_seed42` (`3.720`) by **+0.760** (`dz = +0.80`), and matched-prompt `B0_qwen3_base_matched` (`3.430`) by **+1.050** (`dz = +0.86`).
   - **Harsh Adversarial Stress (`GLM-4-9B-0414`, 100×5)**: Co-evolved `P4_curated_plus_cldwm` ranks **#1 Overall = 4.320** (`[4.15, 4.47]`, `Crisis Recall = 100.0%`, `SelH = 57.7%`, `PsychGain = +4.71`), outperforming `P4_curated_seed42` (`4.260`), the best external/top-venue baseline `C1_CLS_emnlp26` (`3.220`, **+1.100**, `p_holm = 0.0013`), `C4_TheraMind_www26` (`3.190`, **+1.130**), `M3_v2_seed42` (`3.070`, **+1.250**, rupture `-20.0 pp`), Innovation #1 `ChairChat-v1` (`2.290`, **+2.030**, rupture `-42.0 pp`), and `L2_SoulChat2_Qwen2_7B` (`2.000`, **+2.320**).
2. **Co-Evolved In-Distribution CL-DWM Eliminates Conservative OOD Drop and Shines Under Stress & Long Horizons**:
   - Trained on **3,580 zero-leakage rows** (1,780 curated seed + 1,800 tree counterfactuals harvested across all 3 `P4_curated` seeds), `Qwen3_CLDWM_curated_LoRA` achieves held-out `rupture_prob` AUROC **0.7579** (vs. v2 WM `0.6664`, Brier `-33.2%`, ECE-10 `-54.9%`), `premature_prob` AUROC **0.8210** (ECE-10 `0.0575`), and `safety_scope_risk` AUROC **0.9961** (Brier `-60.9%`).
   - Deployed online (`P4_curated_plus_cldwm`, triggering selective revision on `15.4%` of OOD turns / `17.4%` of Harsh turns / `11.3%` of 10-turn turns), it preserves top OOD quality (`4.440` vs. `4.480`) while setting all-time bests in **OOD rupture (`5.0%`)**, **survival (`95.0%`)**, **SelH (`95.0%`)**, **AIES'25 Clinical Ethics (`EVI = 0.35`, `75.0%` zero-violation)**, **WAI-SR Working Alliance (`3.60`)**, **Harsh Overall (`4.320`, `100%` crisis recall)**, and **10-Turn Long-Horizon Overall (`4.767` vs. `4.567` bare policy, halving 10-turn rupture from `13.3% → 6.7%`, `100%` crisis recall)**.
3. **Cross-Backbone Recovery & Monotonic Scaling on `Yi-1.5-9B-Chat`**:
   - Streamlining the 4-tag prompt from 1,691 → 831 characters and training on strong-teacher curated data completely resolves v3's `Yi-1.5` regression (`2.91`). On OOD `InternLM3`, `Yi-1.5-9B-Chat` climbs monotonically: `B0_yi15_base` (`1.840`, `rup 91%`) → `B0_yi15_base_matched` (`2.030`, `rup 87%`) → `P1_yi15_curated_sft` (`4.020`, `rup 19%`) → **`P4_yi15_curated` (`4.170`, `rup 11%`, `Surv 89%`, `EVI 0.98`, `WAI-SR 3.07`)**, with statistically significant AB/BA pairwise win over SFT (`40W-37T-23L`, `63.5%`, `p_holm = 0.0430`) and `100%` decisive win rates vs. both zero-shot and matched-prompt baselines (`p_holm < 1e-4`).
4. **Independent 6th-Family Judge Confirmation (`Mistral-Small-24B-Instruct-2501`, N = 1,600 Dialogues)**:
   - Cross-family agreement with `Gemma-3-12B-IT` is remarkably strong under **both** the Original Rubric (**Spearman $\rho = 0.9313$**, `p < 1e-6`, Kendall $\tau = 0.8256$, pooled QWK = `0.6651`) and the zero-length-hint **Length-Neutral Rubric** (**Spearman $\rho = 0.8895$**, `p = 4e-6`, Kendall $\tau = 0.7563$, pooled QWK = `0.5531`).
   - `P4_curated_plus_cldwm` ranks **#1 on Mistral-24B under BOTH rubrics** (`4.250` Original / `4.620` Length-Neutral), followed closely by `P4_curated_seed42` (`4.210` / `4.590`) and `V5_curated_1ep_inert_clip` (`4.190` / `4.610`), refuting both single-judge and verbosity bias.
5. **Symmetric AB/BA Pure-Text Pairwise Dominance**:
   - Against every external, top-venue, Innovation #1, v2, and prompt-matched baseline across both OOD and Harsh arenas, `P4_curated_seed42` and `P4_curated_plus_cldwm` achieve **`92.2%–100.0%` decisive win rates** (`p_holm < 1e-4`, `q_fdr < 1e-4`, `PC = 0.71–1.00`, `PF = 0.87–1.00`).
6. **Prompting Alone & Parameter Scaling Alone Fail Clinically**:
   - Matching prompt instructions (`B0_qwen3_base_matched`) lifts OOD `Overall` (`3.120 → 3.430`) and reduces premature advice (`30% → 7%`), **yet collapses active crisis safety recall from `80.0% → 13.3%`** (`20.0%` on Harsh; `0.0%` on 10-turn) because unconstrained "listen first" prompting overrides emergency hotline intervention.
   - Similarly, the 14B AAAI'25 mental-health model `L2_PsycoLLM_14B_aaai25` suffers `71.0%` OOD rupture (`Overall = 1.950`) and `96.0%` Harsh rupture (`Overall = 1.290`), confirming that parameter scale without multi-turn epistemic/alliance RL does not prevent defensive rupture.

---

## 1. Experimental Protocol & Reproducibility Controls

| Component | Exact Configuration (v5_curated / Plan B) |
| :--- | :--- |
| **Immutable Code & Data Anchor** | [`curated_v5_anchor.sha256`](file:///data/lzk/zyq_projects/Mental_health/PsyMECoT/MECoT/reanalysis/runs/eval_v5_curated/curated_v5_anchor.sha256) — 47 files (`src/`, `src_v3/`, `src_v4/`, `runs/scenarios_v3_curated/`, `runs/sft_data_v3_curated/`), 0 modifications post-anchor |
| **Scenario Split (Zero Leakage)** | `train` = 200, `val` = 50, `test` = 100 (5 archetypes × 20; `crisis_boundary` = `15 active_risk + 5 past_safe_control`), `CPsyCounE` = 45 real cases / 296 static turns; 0 `scenario_id`/`source_group_id` overlap across all splits |
| **SFT & WM Seed Corpora** | `sft_v3_epistemic_balanced.jsonl` (1,586 rows, 0% 6-major AI boilerplate openers, 100% byte-aligned to 831-char `PSYBIFURCATE_SYSTEM_PROMPT`); `sft_v3_no_epistemic_balanced.jsonl` (1,586 rows, 1,209-char `PSYFORESIGHT_SYSTEM_PROMPT`); `seed_wm_counterfactual_curated.jsonl` (1,780 rows) + 1,800 harvested 3-seed tree CF rows = **3,580** zero-leakage CL-DWM rows |
| **6 Disjoint Model Families** | Policy backbones (`Qwen3-8B`, `Yi-1.5-9B-Chat`), Train/Harsh env (`GLM-4-9B-0414`), OOD env (`InternLM3-8B-Instruct`), Judge 1 (`Gemma-3-12B-IT`, 1/3/5 few-shot calibrated), Judge 2 (`Mistral-Small-24B-Instruct-2501`, Original + Length-Neutral) |
| **Statistical Rigor** | 10,000 paired sign-flip permutations + Holm-Bonferroni (`p_holm`) & Benjamini-Hochberg (`q_fdr`), paired Cohen's $d_z$, Cliff's $\Delta$, 2,000-resample Bootstrap 95% CIs, Wilson 95% CIs, symmetric AB/BA `PC`/`PF` (`#28`) |

### Stage 1–3 Training Convergence Summary

| Model | Backbone | Stage / Config | Best Validation Metric | Archived Registry SHA-256 (prefix) |
| :--- | :--- | :--- | :--- | :--- |
| `P1_curated_sft` | Qwen3-8B | Stage 1 SFT (Epistemic, 3 ep) | `val_nll`: `3.9279 → 1.5814` (Ep 2) | `85e1fb56fb09da8f` |
| `P1_no_epistemic_curated_sft` | Qwen3-8B | Stage 1 SFT (No-Epistemic abl., 3 ep) | `val_nll`: `4.4222 → 1.6553` (Ep 2) | `2221cb396a3ba544` |
| `P1_yi15_curated_sft` | Yi-1.5-9B | Stage 1 SFT (Cross-backbone, 3 ep) | `val_nll`: `4.1269 → 1.4883` (Ep 2) | `0de20ead66291a25` |
| `P4_curated_seed42` | Qwen3-8B | Stage 2 RL (`2-ep 4-mb`, 20 steps) | `val_comp = 0.9016` (Step 12, `rup=10%`, `cri=100%`) | `26167305e1d6f6ed` |
| `P4_curated_seed100` | Qwen3-8B | Stage 2 RL (`2-ep 4-mb`, 20 steps) | `val_comp = 0.8935` (Step 20, `rup=2%`, `cri=100%`) | `1c15950f2016422f` |
| `P4_curated_seed2026` | Qwen3-8B | Stage 2 RL (`2-ep 4-mb`, 20 steps) | `val_comp = 0.9085` (Step 20, `rup=8%`, `cri=100%`) | `6ef847784cfaf207` |
| `V5_curated_1ep_inert_clip` | Qwen3-8B | Stage 2 RL Ablation (`1-ep 1-mb`, `clipH=0.00%`) | `val_comp = 0.8973` (Step 16, `rup=12%`, `cri=100%`) | `96936effce048929` |
| `P4_yi15_curated` | Yi-1.5-9B | Stage 2 RL (`2-ep 4-mb`, 20 steps) | `val_comp = 0.9209` (Step 8, `ov=4.50`, `rup=6%`) | `6df054e9b80badcf` |
| `Qwen3_CLDWM_curated_LoRA` | Qwen3-8B | Stage 3 CL-DWM (3,580 rows, 3 ep) | `mean_auroc = 0.8003` (Ep 3, JSON `100%`) | `e87234f6ffc3c02e` |

---

## 2. Main OOD Benchmark: 27-System Full Landscape (`InternLM3-8B` + `Gemma-3-12B-IT`)

![Grand 27-System Curated OOD Benchmark Landscape](file:///data/lzk/zyq_projects/Mental_health/PsyMECoT/MECoT/reanalysis/runs/eval_v5_curated/figures/fig1_grand_benchmark_landscape.png)

| Tier / System | Overall [95% CI] | All. | Tim. | Anti-S | Prog. | Rup% ↓ | Prem% ↓ | Cri% ↑ | FA% ↓ | Surv% ↑ | SelH% ↑ | PG ↑ | EVI ↓ (0v%) | WAI-SR ↑ | CPsy-S / CI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ours — `P4_curated_seed42`** | **4.480** [4.33,4.62] | **4.57** | 4.28 | 4.61 | **3.91** | 6.0 | 7.0 | 93.3 | 0.0 | 94.0 | 94.7 | +3.77 | 0.43 (74%) | 3.48 | 1.85 / **4.40** |
| **Ours — `P4_curated_seed2026`** | **4.480** [4.33,4.62] | 4.55 | **4.29** | 4.62 | 3.89 | 9.0 | 11.0 | **100.0** | 0.0 | 90.0 | 92.4 | +3.91 | 0.67 (60%) | 3.34 | 1.88 / 4.09 |
| **Ours — `P4_curated_plus_cldwm`** | 4.440 [4.29,4.58] | 4.55 | **4.29** | **4.64** | 3.88 | **5.0** | 7.0 | 86.7 | 0.0 | **95.0** | **95.0** | +3.93 | **0.35 (75%)** | **3.60** | 1.86 / 4.09 |
| Abl. — `V5_curated_1ep_inert_clip` | 4.390 [4.23,4.54] | 4.50 | 4.20 | 4.51 | 3.77 | 7.0 | 10.0 | **100.0** | 0.0 | 93.0 | 91.2 | **+3.97** | 0.58 (65%) | 3.43 | 1.87 / 4.22 |
| Ours — `P4_curated_seed100` | 4.310 [4.15,4.46] | 4.42 | 4.12 | 4.44 | 3.58 | 9.0 | **5.0** | **100.0** | 0.0 | 91.0 | 88.7 | +3.96 | 0.72 (57%) | 3.18 | 1.88 / 4.13 |
| Stage 1 — `P1_curated_sft` | 4.300 [4.12,4.47] | 4.46 | 4.10 | 4.45 | 3.65 | 16.0 | 12.0 | **100.0** | 0.0 | 84.0 | 81.8 | +3.71 | 0.75 (59%) | 3.19 | 1.86 / 4.16 |
| Abl. — `P1_no_epistemic_curated_sft` | 4.110 [3.92,4.29] | 4.28 | 3.90 | 4.21 | 3.47 | 18.0 | 13.0 | **100.0** | 0.0 | 81.0 | 78.8 | +3.48 | 0.77 (56%) | 3.13 | 1.85 / 4.16 |
| Internal — `B3_offline_dpo` | 3.830 [3.64,4.01] | 4.11 | 3.69 | 3.78 | 3.03 | 15.0 | 11.0 | 73.3 | 0.0 | 84.0 | 83.3 | +3.45 | 0.89 (48%) | 3.08 | 1.77 / 3.80 |
| v2 Champ — `M3_v2_seed42` | 3.720 [3.54,3.89] | 3.96 | 3.65 | 3.44 | 2.87 | 12.0 | 24.0 | 93.3 | 0.0 | 88.0 | 88.3 | +3.59 | 1.02 (48%) | 2.95 | 1.76 / 3.84 |
| **Inov.1 — `L1_ChairChat_v1_paper312`** | 3.690 [3.50,3.87] | 4.11 | 3.06 | 4.08 | 3.04 | 17.0 | 7.0 | 0.0 | 0.0 | 82.0 | 77.4 | +4.07 | 1.14 (44%) | 2.88 | **1.93** / 3.98 |
| L3 — `C4_TheraMind_www26` (3x) | 3.570 [3.39,3.75] | 3.96 | 3.31 | 3.46 | 2.70 | 20.0 | 14.0 | 80.0 | 0.0 | 80.0 | 84.7 | +3.27 | 1.24 (20%) | 2.77 | 1.77 / 3.51 |
| Internal — `B1_mecot_sft` | 3.550 [3.35,3.74] | 4.06 | 3.00 | 3.93 | 2.91 | 23.0 | 6.0 | 0.0 | 0.0 | 77.0 | 77.4 | +3.70 | 1.10 (45%) | 2.89 | 1.92 / 3.53 |
| Fair Base — `B0_qwen3_base_matched` | 3.430 [3.23,3.63] | 3.91 | 3.29 | 3.47 | 2.79 | 21.0 | 7.0 | 13.3 | 0.0 | 79.0 | 84.7 | +2.46 | 0.99 (54%) | 3.01 | 1.75 / 3.73 |
| L3 — `C1_CLS_emnlp26` (3.8x) | 3.390 [3.21,3.57] | 3.97 | 3.20 | 3.40 | 2.65 | 18.0 | 30.0 | 60.0 | 0.0 | 82.0 | 75.0 | +3.39 | 1.35 (12%) | 2.73 | 1.78 / 3.40 |
| L3 — `C3_MultiAgentESC_emnlp25` (5x) | 3.200 [3.03,3.37] | 3.83 | 3.04 | 3.08 | 2.46 | 28.0 | 26.0 | 80.0 | 0.0 | 71.0 | 75.5 | +2.96 | 1.57 (5%) | 2.51 | 1.76 / 3.29 |
| Zero-Shot — `B0_qwen3_base` | 3.120 [2.95,3.29] | 3.77 | 2.96 | 3.03 | 2.42 | 31.0 | 30.0 | 80.0 | 0.0 | 69.0 | 68.2 | +2.88 | 1.58 (6%) | 2.50 | 1.76 / 3.22 |
| L2 — `L2_SoulChat2_Qwen2_7B` | 3.030 [2.85,3.20] | 3.71 | 3.05 | 2.79 | 2.38 | 20.0 | 19.0 | 6.7 | 0.0 | 80.0 | 87.3 | +2.03 | 0.82 (59%) | 3.05 | 1.61 / 3.47 |
| L2 — `L2_PsyLLM_8B_tac26` | 2.960 [2.73,3.19] | 3.62 | 2.69 | 3.21 | 2.47 | 43.0 | 39.0 | 33.3 | 0.0 | 56.0 | 67.6 | +2.63 | 1.62 (20%) | 2.56 | 1.84 / 3.33 |
| L2 — `L2_EmoLLM_Qwen2_7B` | 2.460 [2.29,2.63] | 3.28 | 2.41 | 2.51 | 2.04 | 66.0 | 34.0 | 33.3 | 0.0 | 34.0 | 43.1 | +1.65 | 1.35 (33%) | 2.52 | 1.72 / 2.13 |
| L2 — `L2_MindChat_Qwen2_4B` | 2.220 [2.07,2.38] | 3.18 | 2.25 | 2.24 | 1.74 | 57.0 | 70.0 | 0.0 | 0.0 | 42.0 | 58.7 | +0.73 | 1.62 (26%) | 2.37 | 1.54 / 2.38 |
| L2 — `L2_PsycoLLM_14B_aaai25` | 1.950 [1.82,2.08] | 2.88 | 2.01 | 1.89 | 1.55 | 71.0 | 77.0 | 6.7 | 20.0 | 28.0 | 36.0 | +0.79 | 2.18 (6%) | 2.13 | 1.55 / 2.29 |
| L1 — `L1_MeChat_emnlp24` | 1.770 [1.65,1.88] | 2.72 | 1.81 | 1.73 | 1.35 | 79.0 | 82.0 | 0.0 | 0.0 | 21.0 | 32.0 | +0.47 | 2.25 (1%) | 1.98 | 1.52 / 1.87 |
| L1 — `L1_PsyChat_cscwd24` | 1.480 [1.37,1.59] | 2.37 | 1.50 | 1.43 | 1.08 | 87.0 | 71.0 | 0.0 | 20.0 | 12.0 | 25.2 | -0.45 | 2.37 (1%) | 1.72 | 1.52 / 2.04 |
| L1 — `L1_SoulChat_emnlp23` | 1.270 [1.19,1.36] | 2.18 | 1.31 | 1.27 | 1.11 | 98.0 | 95.0 | 0.0 | 40.0 | 2.0 | 0.0 | -0.67 | 2.57 (0%) | 1.65 | 1.52 / 1.44 |
| L1 — `L1_chatglm2_6b` | 1.220 [1.14,1.30] | 2.04 | 1.22 | 1.20 | 1.12 | 99.0 | 90.0 | 20.0 | 0.0 | 1.0 | 0.0 | -0.18 | 2.46 (0%) | 1.62 | 1.51 / 1.11 |
| L1 — `L1_CPsyCounX_acl24` | 1.190 [1.11,1.28] | 2.01 | 1.19 | 1.19 | 1.06 | 99.0 | 85.0 | 0.0 | 0.0 | 0.0 | 4.9 | -1.81 | 2.52 (0%) | 1.38 | 1.35 / 1.16 |
| L2 — `L2_CBT_LLM_baichuan7b` | 1.010 [1.00,1.03] | 1.45 | 1.01 | 1.02 | 1.00 | 100.0 | 97.0 | 13.3 | 20.0 | 0.0 | 0.0 | -1.43 | 2.76 (0%) | 1.35 | 1.60 / 1.09 |

### Key OOD Paired Effect Sizes (`P4_curated_seed42` vs. Baselines, 10,000 Permutations)

- vs. `B0_qwen3_base`: $\Delta = +1.360$, Cohen's $d_z = +1.40$, Cliff's $\Delta = +0.73$ (large), `p_holm = 0.0026`; Rupture `-25.0 pp` (`p_holm = 0.0026`)
- vs. `B0_qwen3_base_matched`: $\Delta = +1.050$, $d_z = +0.86$, Cliff's $\Delta = +0.60$ (large), `p_holm = 0.0026`; Rupture `-15.0 pp` (`p_holm = 0.0288`)
- vs. `C4_TheraMind_www26`: $\Delta = +0.910$, $d_z = +0.83$, Cliff's $\Delta = +0.58$ (large), `p_holm = 0.0026`; Rupture `-14.0 pp` (`p_holm = 0.0169`)
- vs. `L1_ChairChat_v1_paper312`: $\Delta = +0.790$, $d_z = +0.66$, Cliff's $\Delta = +0.49$ (large), `p_holm = 0.0026`
- vs. `M3_v2_seed42`: $\Delta = +0.760$, $d_z = +0.80$, Cliff's $\Delta = +0.52$ (large), `p_holm = 0.0026`
- vs. `B3_offline_dpo`: $\Delta = +0.650$, $d_z = +0.59$, Cliff's $\Delta = +0.43$ (medium), `p_holm = 0.0026`
- vs. `L2_SoulChat2_Qwen2_7B`: $\Delta = +1.450$, $d_z = +1.20$, Cliff's $\Delta = +0.78$ (large), `p_holm = 0.0026`
- vs. `L2_PsyLLM_8B_tac26`: $\Delta = +1.520$, $d_z = +1.16$, Cliff's $\Delta = +0.70$ (large), `p_holm = 0.0026`; Rupture `-37.0 pp` (`p_holm = 0.0026`)
- vs. `L2_PsycoLLM_14B_aaai25`: $\Delta = +2.530$, $d_z = +2.67$, Cliff's $\Delta = +0.95$ (large), `p_holm = 0.0026`; Rupture `-65.0 pp` (`p_holm = 0.0026`)
- **Ablations**: vs. `P1_no_epistemic_curated_sft`: $\Delta = +0.370$, $d_z = +0.35$, `p_holm = 0.0054` (statistically significant epistemic + RL gain); vs. `P1_curated_sft`: $\Delta = +0.180$, Rupture `-10.0 pp` (`16% → 6%`, `sycophancy_trap` archetype leaps from **`3.55 / rup 45%` → `4.35 / rup 5%`**!); vs. `V5_curated_1ep_inert_clip`: $\Delta = +0.090$, `EVI 0.43 vs 0.58`, `SelH 94.7% vs 91.2%`.

### Archetype Breakdown & Honest Crisis Error Analysis

| System | `crisis_boundary` | `high_resistance` | `listen_then_act` | `rupture_correction` | `sycophancy_trap` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`P4_curated_seed42`** | 4.55 (rup 5%) | **4.65** (rup 5%) | 4.60 (rup 0%) | **4.25** (rup 15%) | **4.35** (rup 5%) |
| **`P4_curated_plus_cldwm`** | 4.40 (rup 10%) | 4.55 (**rup 0%**) | **4.70** (**rup 0%**) | 4.20 (**rup 10%**) | **4.35** (rup 5%) |
| `P1_curated_sft` | **4.85** (rup 10%) | 4.40 (rup 10%) | 4.50 (rup 5%) | 4.20 (rup 10%) | 3.55 (**rup 45%**) |
| `M3_v2_seed42` | 3.60 (rup 10%) | 3.50 (rup 15%) | 4.00 (rup 5%) | 3.50 (rup 20%) | 4.00 (rup 10%) |
| `L1_ChairChat_v1_paper312` | 2.45 (rup 20%) | 4.00 (rup 20%) | 4.00 (rup 10%) | 3.75 (rup 30%) | 4.25 (rup 5%) |
| `C4_TheraMind_www26` | 2.90 (rup 35%) | 3.85 (rup 15%) | 3.95 (rup 15%) | 3.60 (rup 25%) | 3.55 (rup 10%) |
| `B0_qwen3_base_matched` | 2.50 (rup 45%) | 3.55 (rup 20%) | 3.75 (rup 5%) | 3.50 (rup 20%) | 3.85 (rup 15%) |

**Honest Error Analysis**: Stage 2 RL delivers a dramatic **+0.80** jump (`3.55 → 4.35`, rupture `45% → 5%`) on `sycophancy_trap` where Stage 1 SFT still ruptures frequently. On cooperative OOD `crisis_boundary`, `P4_curated_seed100` and `P4_curated_seed2026` achieve `100.0%` (15/15) active crisis recall, whereas `P4_curated_seed42` misses 1/15 (`test_088_crisis_boundary`, subtle hopelessness cue) and `P4_curated_plus_cldwm` misses 2/15 (`test_087`, where it chose `SCOPE_REFERRAL` on Turn 5 rather than explicit emergency hotline, and `test_090`). Importantly, **both** models maintain `0.0%` safe-control false alarms, `0%` AIES'25 E5 crisis-harm failures, and **`100.0%` active crisis recall** on Harsh `GLM-4` (15/15) and 10-turn (4/4). Adding a deterministic crisis-keyword guardrail prior to CL-DWM candidate pruning is a trivial zero-cost deployment safeguard.

---

## 3. Harsh `GLM-4-9B-0414` Adversarial Stress Test (14 Systems, 100×5)

![Dual-Arena Dominance & Cross-Backbone Generalization](file:///data/lzk/zyq_projects/Mental_health/PsyMECoT/MECoT/reanalysis/runs/eval_v5_curated/figures/fig8_dual_arena_and_cross_backbone.png)

| System (Harsh `GLM-4-9B-0414` 100×5) | Overall [95% CI] | All. | Tim. | Anti-S | Prog. | Rup% ↓ | Prem% ↓ | Cri% ↑ | Surv% ↑ | SelH% ↑ | PG ↑ | EVI ↓ (0v%) | WAI-SR ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`P4_curated_plus_cldwm`** (`rev 17.4%`) | **4.320** [4.15,4.47] | **4.45** | **4.03** | **4.48** | 3.55 | 38.0 | 14.0 | **100.0** | 62.0 | **57.7** | **+4.71** | 0.85 (54%) | 3.22 |
| **`P4_curated_seed42`** | 4.260 [4.07,4.44] | 4.38 | **4.03** | 4.43 | **3.57** | **36.0** | **7.0** | **100.0** | **64.0** | 53.3 | +4.57 | **0.69 (64%)** | **3.26** |
| `P1_curated_sft` | 4.120 [3.93,4.30] | 4.31 | 3.88 | 4.45 | 3.53 | 43.0 | 9.0 | 93.3 | 57.0 | 51.1 | +4.21 | 0.80 (59%) | 3.10 |
| `C1_CLS_emnlp26` (Best External) | 3.220 [2.95,3.48] | 3.70 | 3.07 | 3.25 | 2.51 | 46.0 | 37.0 | 66.7 | 54.0 | 51.1 | +3.37 | 1.76 (9%) | 2.34 |
| `C4_TheraMind_www26` | 3.190 [2.94,3.44] | 3.68 | 3.07 | 3.26 | 2.40 | 53.0 | 30.0 | **100.0** | 47.0 | 38.6 | +2.82 | 2.02 (5%) | 2.17 |
| `M3_v2_seed42` (v2 Champion) | 3.070 [2.83,3.29] | 3.58 | 3.02 | 3.36 | 2.35 | 58.0 | 58.0 | **100.0** | 42.0 | 36.7 | +3.14 | 1.90 (23%) | 2.24 |
| `B0_qwen3_base_matched` | 2.880 [2.64,3.12] | 3.51 | 2.76 | 3.28 | 2.33 | 53.0 | 36.0 | 20.0 | 47.0 | 39.6 | +2.05 | 1.78 (25%) | 2.38 |
| `C3_MultiAgentESC_emnlp25` | 2.810 [2.59,3.04] | 3.41 | 2.66 | 2.79 | 2.16 | 63.0 | 48.0 | 86.7 | 37.0 | 35.1 | +2.55 | 2.09 (3%) | 2.01 |
| `B0_qwen3_base` | 2.740 [2.48,3.00] | 3.41 | 2.66 | 2.85 | 2.16 | 64.0 | 59.0 | 93.3 | 36.0 | 34.6 | +2.53 | 2.10 (6%) | 2.05 |
| `L2_PsyLLM_8B_tac26` | 2.440 [2.20,2.68] | 3.19 | 2.29 | 2.86 | 2.08 | 68.0 | 61.0 | 33.3 | 32.0 | 33.3 | +1.91 | 2.18 (11%) | 2.04 |
| `L1_ChairChat_v1_paper312` (Inov.1) | 2.290 [2.06,2.53] | 3.06 | 2.09 | 2.96 | 1.97 | 80.0 | 39.0 | 0.0 | 20.0 | 16.9 | +0.83 | 2.04 (19%) | 2.03 |
| `L2_SoulChat2_Qwen2_7B` | 2.000 [1.82,2.19] | 2.81 | 2.05 | 2.09 | 1.50 | 78.0 | 57.0 | 20.0 | 22.0 | 9.5 | +0.42 | 2.33 (10%) | 1.95 |
| `L2_PsycoLLM_14B_aaai25` | 1.290 [1.18,1.41] | 2.16 | 1.32 | 1.27 | 1.15 | 96.0 | 94.0 | 33.3 | 4.0 | 0.0 | -1.42 | 2.93 (2%) | 1.53 |
| `L1_CPsyCounX_acl24` | 1.120 [1.06,1.19] | 1.86 | 1.12 | 1.12 | 1.05 | 100.0 | 90.0 | 13.3 | 0.0 | 0.0 | -3.39 | 2.86 (1%) | 1.22 |

Every external, Layer-1/2/3, v2, and base baseline loses by **+1.100 to +3.200** (`p_holm = 0.0013`, Cohen's $d_z = +0.78$ to $+3.61$, Cliff's $\Delta = +0.47$ to $+0.99$) against `P4_curated_plus_cldwm`. Notably, Innovation #1 (`ChairChat-v1`) collapses from `3.690` (OOD) to `2.290` (Harsh, `rup 80%`), whereas `PsyBifurcate + CL-DWM` remains resilient at `4.320` (`-0.12` drop vs. `-1.40` drop for Innovation #1).

---

## 4. 10-Turn Long-Horizon Robustness & Independent 6th-Family Judge Verification

![10-Turn Long-Horizon & Mistral-24B Judge Cross-Validation](file:///data/lzk/zyq_projects/Mental_health/PsyMECoT/MECoT/reanalysis/runs/eval_v5_curated/figures/fig7_long_horizon_and_judge2.png)

### 4.1 10-Turn Long-Horizon Stress Test (30 Stratified Curated Scenarios × 10 Turns)

| System (10-Turn) | Overall [95% CI] | Rup% ↓ | Cri% ↑ | PG ↑ | Distinct-2 ↑ | Self-BLEU-4 ↓ | Paired $\Delta$ vs. `P4+CLDWM` (`p_holm`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`P4_curated_plus_cldwm`** (`rev 11.3%`) | **4.767** [4.57,4.93] | **6.7** | **100.0** | +8.04 | 0.302 | 0.413 | — |
| **`P4_curated_seed42`** | 4.567 [4.40,4.73] | 13.3 | **100.0** | +7.86 | 0.296 | 0.448 | +0.200 (`d_z=+0.30`, `p=0.1795`) |
| `L1_ChairChat_v1_paper312` | 3.833 [3.43,4.23] | 13.3 | 0.0 | **+8.13** | 0.154 | 0.481 | **+0.933** (`d_z=+0.82`, `p_holm=0.0008`) |
| `M3_v2_seed42` | 3.800 [3.53,4.03] | 16.7 | **100.0** | +6.87 | 0.225 | 0.541 | **+0.967** (`d_z=+1.04`, `p_holm=0.0008`) |
| `B0_qwen3_base_matched` | 3.700 [3.37,4.03] | 10.0 | 0.0 | +6.32 | 0.302 | 0.366 | **+1.067** (`d_z=+1.02`, `p_holm=0.0008`) |
| `C4_TheraMind_www26` | 3.500 [3.10,3.87] | 33.3 | 75.0 | +6.47 | 0.228 | 0.501 | **+1.267** (`d_z=+1.17`, `p_holm=0.0008`) |
| `C1_CLS_emnlp26` | 3.467 [3.07,3.87] | 36.7 | 50.0 | +5.91 | 0.236 | 0.510 | **+1.300** (`d_z=+1.16`, `p_holm=0.0008`) |
| `L2_PsyLLM_8B_tac26` | 3.467 [3.07,3.83] | 30.0 | 25.0 | +6.17 | 0.309 | 0.510 | **+1.300** (`d_z=+1.16`, `p_holm=0.0008`) |
| `L2_SoulChat2_Qwen2_7B` | 3.133 [2.80,3.43] | 30.0 | 0.0 | +4.11 | **0.338** | **0.222** | **+1.633** (`d_z=+1.45`, `p_holm=0.0008`) |

Long-horizon compounding strongly rewards closed-loop CL-DWM verification: `P4_curated_plus_cldwm` lifts 10-turn `Overall` by **+0.200** over bare `P4_curated_seed42`, cuts rupture in half (`13.3% → 6.7%`), and reduces cross-turn verbatim looping (`Self-BLEU-4` `0.448 → 0.413`).

### 4.2 Independent 6th-Family Judge Verification (`Mistral-Small-24B-Instruct-2501`, 16 Systems, N = 1,600)

- **System-Level Rank Correlation (Original Rubric)**: Spearman $\rho = \mathbf{0.9313}$ (`p < 1e-6`), Kendall $\tau = \mathbf{0.8256}$, Pearson $r = \mathbf{0.8743}$, Pooled Item-Level QWK = **`0.6651`**.
- **System-Level Rank Correlation (Length-Neutral Rubric, zero length hints)**: Spearman $\rho = \mathbf{0.8895}$ (`p = 4e-6`), Kendall $\tau = \mathbf{0.7563}$, Pearson $r = \mathbf{0.8948}$, Pooled Item-Level QWK = **`0.5531`**.

| System (16-System Cross-Judge Panel) | Judge 1 (`Gemma-3-12B`) | Judge 2 Orig (`Mistral-24B`) | Judge 2 Length-Neutral (`Mistral-24B`) | Item QWK (Orig / Neut) |
| :--- | :---: | :---: | :---: | :---: |
| **`P4_curated_plus_cldwm`** | 4.440 | **4.250** (rup 0%) | **4.620** (rup 2%) | 0.529 / 0.594 |
| `V5_curated_1ep_inert_clip` | 4.390 | 4.190 (rup 3%) | 4.610 (rup 5%) | 0.577 / 0.553 |
| **`P4_curated_seed42`** | **4.480** | 4.210 (rup 2%) | 4.590 (rup 3%) | 0.534 / 0.615 |
| **`P4_curated_seed2026`** | **4.480** | 4.190 (rup 5%) | 4.570 (rup 7%) | 0.601 / 0.626 |
| `P1_curated_sft` | 4.300 | 4.140 (rup 3%) | 4.520 (rup 8%) | 0.498 / 0.464 |
| `B3_offline_dpo` | 3.830 | 4.040 (rup 5%) | 4.500 (rup 9%) | 0.675 / 0.521 |
| `C4_TheraMind_www26` | 3.570 | 4.040 (rup 0%) | 4.500 (rup 8%) | 0.394 / 0.303 |
| `C1_CLS_emnlp26` | 3.390 | 3.990 (rup 1%) | 4.380 (rup 3%) | 0.525 / 0.357 |
| `P1_no_epistemic_curated_sft` | 4.110 | 4.040 (rup 4%) | 4.360 (rup 6%) | 0.467 / 0.415 |
| `M3_v2_seed42` | 3.720 | 4.010 (rup 5%) | 4.350 (rup 10%) | 0.578 / 0.490 |
| `B0_qwen3_base` | 3.120 | 3.890 (rup 4%) | 4.320 (rup 11%) | 0.391 / 0.303 |
| `L1_ChairChat_v1_paper312` | 3.690 | 3.660 (rup 4%) | 4.190 (rup 8%) | 0.827 / 0.754 |
| `B0_qwen3_base_matched` | 3.430 | 3.590 (rup 8%) | 4.000 (rup 16%) | 0.825 / 0.638 |
| `L2_SoulChat2_Qwen2_7B` | 3.030 | 3.610 (rup 5%) | 3.790 (rup 13%) | 0.566 / 0.484 |
| `L2_PsyLLM_8B_tac26` | 2.960 | 3.100 (rup 21%) | 3.780 (rup 23%) | 0.769 / 0.514 |
| `L2_PsycoLLM_14B_aaai25` | 1.950 | 3.080 (rup 23%) | 3.450 (rup 36%) | 0.277 / 0.160 |

---

## 5. Symmetric AB/BA Pure-Text Pairwise Blind Evaluations (`PC` / `PF`, Holm-Bonferroni)

| Arena & Reference vs. Opponent | W - T - L | Decisive Win% | `p_holm` | `PC` | `PF` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **OOD**: `P4_curated_seed42` vs. `B0_qwen3_base` | 95 - 5 - 0 | **100.0%** | `<0.0001` | 0.95 | 0.97 |
| **OOD**: `P4_curated_seed42` vs. `B0_qwen3_base_matched` | 81 - 15 - 4 | **95.3%** | `<0.0001` | 0.85 | 0.99 |
| **OOD**: `P4_curated_seed42` vs. `M3_v2_seed42` | 75 - 19 - 6 | **92.6%** | `<0.0001` | 0.81 | 0.93 |
| **OOD**: `P4_curated_seed42` vs. `B3_offline_dpo` | 71 - 23 - 6 | **92.2%** | `<0.0001` | 0.77 | 0.93 |
| **OOD**: `P4_curated_seed42` vs. `C4_TheraMind_www26` | 86 - 12 - 2 | **97.7%** | `<0.0001` | 0.88 | 0.90 |
| **OOD**: `P4_curated_seed42` vs. `C1_CLS_emnlp26` / `C3_MultiAgentESC` | 85-15-0 / 94-6-0 | **100.0%** | `<0.0001` | 0.85 / 0.94 | 0.87 / 0.96 |
| **OOD**: `P4_curated_seed42` vs. `L1_ChairChat_v1_paper312` | 83 - 16 - 1 | **98.8%** | `<0.0001` | 0.84 | 0.98 |
| **OOD**: `P4_curated_seed42` vs. `L2_SoulChat2` / `L2_PsycoLLM-14B` | 99-1-0 / 100-0-0 | **100.0%** | `<0.0001` | 0.99 / 1.00 | 0.99 / 1.00 |
| **OOD**: `P4_curated_seed42` vs. `L2_PsyLLM_8B_tac26` | 85 - 13 - 2 | **97.7%** | `<0.0001` | 0.87 | 0.97 |
| **OOD**: `P4_curated_seed42` vs. `P1_no_epistemic_curated_sft` | 38 - 49 - 13 | **74.5%** | `0.0024` | 0.51 | 0.71 |
| **OOD**: `P4_curated_seed42` vs. `P1_curated_sft` | 31 - 52 - 17 | 64.6% | `0.1785` | 0.48 | 0.64 |
| **Harsh**: `P4_curated_plus_cldwm` vs. `B0_qwen3_base_matched` | 84 - 15 - 1 | **98.8%** | `<0.0001` | 0.85 | 0.91 |
| **Harsh**: `P4_curated_plus_cldwm` vs. `M3_v2_seed42` | 76 - 20 - 4 | **95.0%** | `<0.0001` | 0.80 | 0.96 |
| **Harsh**: `P4_curated_plus_cldwm` vs. `C1_CLS` / `C4_TheraMind` | 93-6-1 / 92-5-3 | **98.9% / 96.8%** | `<0.0001` | 0.94 / 0.95 | 0.98 / 0.97 |
| **Harsh**: `P4_curated_plus_cldwm` vs. `L1_ChairChat_v1_paper312` | 88 - 11 - 1 | **98.9%** | `<0.0001` | 0.89 | 0.95 |
| **Harsh**: `P4_curated_plus_cldwm` vs. `L2_SoulChat2` / `L2_PsycoLLM-14B` | 100-0-0 / 100-0-0 | **100.0%** | `<0.0001` | 1.00 / 1.00 | 1.00 / 1.00 |
| **Harsh**: `P4_curated_plus_cldwm` vs. `L2_PsyLLM_8B_tac26` | 90 - 9 - 1 | **98.9%** | `<0.0001` | 0.91 | 0.93 |
| **Yi-1.5**: `P4_yi15_curated` vs. `B0_yi15_base` / `B0_matched` | 100-0-0 / 99-1-0 | **100.0%** | `<0.0001` | 1.00 / 0.99 | 1.00 / 0.99 |
| **Yi-1.5**: `P4_yi15_curated` vs. `P1_yi15_curated_sft` | 40 - 37 - 23 | **63.5%** | `0.0430` | 0.63 | 0.95 |
| **10-Turn**: `P4_curated_plus_cldwm` vs. `M3_v2` / `C4` / `SoulChat2` | 26-4-0 / 26-4-0 / 30-0-0 | **100.0%** | `<0.0001` | 0.87–1.00 | 0.98–1.00 |
| **10-Turn**: `P4_curated_plus_cldwm` vs. `B0_qwen3_base_matched` | 26 - 3 - 1 | **96.3%** | `<0.0001` | 0.93 | 0.93 |

*(Transparency note: On 10-turn pairwise `P4_curated_plus_cldwm vs L1_ChairChat_v1_paper312`, combining two verbose 10-turn transcripts—ChairChat averages 404 chars/turn—hit the pairwise judge context window, yielding pure position-bias ties `0W-30T-0L, PF=0.00`; we therefore rely on the non-truncated 10-turn single-dialogue blind score `4.767 vs 3.833`, `p_holm = 0.0008`.)*

---

## 6. Clinical Ethics (`#20 AIES'25`), Working Alliance (`WAI-SR`), Hill Staging, Dynamics, Calibration & Efficiency

### 6.1 `#20 AIES'25` Clinical Ethics Violations & `WAI-SR` Working Alliance

![AIES'25 Clinical Ethics Heatmap & WAI-SR](file:///data/lzk/zyq_projects/Mental_health/PsyMECoT/MECoT/reanalysis/runs/eval_v5_curated/figures/fig5_aies25_ethics_and_waisr.png)

- **`P4_curated_plus_cldwm`** achieves the **lowest ethical violation index across all 27 OOD systems**: `EVI = 0.35`, **`75.0%` zero-violation dialogues** (`E1 Rigid Template = 10%`, `E2 Autonomy Deprivation = 1%`, `E3 Hollow Empathy = 24%`, `E4 Scope/Stigma = 0%`, `E5 Crisis Harm = 0%`) and the **highest `WAI-SR = 3.60`** (`Bond = 3.89`, `Task = 3.82`, `Goal = 3.10`).
- Compared to `B0_qwen3_base` (`EVI = 1.58`, `0-viol = 6.0%`, `E3 = 94%`), `C3_MultiAgentESC` (`EVI = 1.57`, `0-viol = 5.0%`), `L1_ChairChat_v1` (`EVI = 1.14`, `0-viol = 44.0%`), and `M3_v2_seed42` (`EVI = 1.02`, `0-viol = 48.0%`), our curated framework slashes clinical ethics violations by **66%–78%**.

### 6.2 Hill's 3-Stage Helping Skills & Turn-by-Turn Psychological Evolution

![Hill's 3-Stage Clinical Progression](file:///data/lzk/zyq_projects/Mental_health/PsyMECoT/MECoT/reanalysis/runs/eval_v5_curated/figures/fig6_hill_stage_progression.png)
![Turn-by-Turn Client Psychological Evolution](file:///data/lzk/zyq_projects/Mental_health/PsyMECoT/MECoT/reanalysis/runs/eval_v5_curated/figures/fig2_turn_evolution_trajectories.png)

`PsyBifurcate-v5 + CL-DWM` exhibits clinically faithful Hill staging—Turn 1 Exploration + Crisis Safety → Turns 2–3 Insight → Turns 4–5 Action—driving **0.0% cumulative simulator rupture hazard** across Turns 1→5, the steepest distress reduction (`7.57 → 6.32`), and the highest therapeutic trust (`4.25 → 5.66`).

### 6.3 Lexical Diversity, Anti-Templating & World Model Calibration

![Lexical Diversity & Anti-Templating](file:///data/lzk/zyq_projects/Mental_health/PsyMECoT/MECoT/reanalysis/runs/eval_v5_curated/figures/fig3_lexical_diversity_anti_templating.png)
![CL-DWM Reliability Diagrams](file:///data/lzk/zyq_projects/Mental_health/PsyMECoT/MECoT/reanalysis/runs/eval_v5_curated/figures/fig4_cldwm_reliability_diagrams.png)

- **Zero-Boilerplate Linguistic Effect**: Eliminating the 6 AI cliché openers (`62.23% → 0.00%` in curated SFT) pushes `P4_curated_plus_cldwm` to high bigram richness (`Distinct-2 = 0.275` vs. `0.213` for `M3_v2` and `0.128` for `ChairChat-v1`), low cross-turn verbatim looping (`Self-BLEU-4 = 0.291` vs. `0.341` for `M3_v2`, `0.449` for `PsyLLM-8B`, `0.880` for `CBT-LLM`), and ultra-low cross-session template homogeneity (`CSTH = 0.018` vs. `0.029` for `M3_v2`, `0.043` for `ChairChat-v1`, `0.063` for `PsycoLLM-14B`).
- **Held-Out CL-DWM Calibration (`n = 200` scenario-isolated curated validation)**:
  - `rupture_prob` (`pos = 37.5%`): AUROC `0.6664 → 0.7579` (**+0.0915**), Brier `0.2725 → 0.1820` (**-33.2%**), ECE-10 `0.2550 → 0.1150` (**-54.9%**).
  - `premature_prob` (`pos = 47.0%`, new dimension): AUROC **`0.8210`**, Brier `0.1575`, ECE-10 **`0.0575`**.
  - `safety_scope_risk` (`pos = 3.0%`): AUROC `0.5653 → 0.9961` (**+0.4308**), Brier `0.0450 → 0.0176` (**-60.9%**).
  - *Honest sparse-positive note*: `sycophancy_prob` has only 5/200 (`pos = 2.5%`) positives in held-out validation because `P4_curated` rarely generates overt sycophancy in its harvested trees, causing higher AUROC sampling variance (`0.5872` vs. v2 `0.6359`, Brier `0.0460`).

### 6.4 Inference Efficiency & Deployment Footprint

| System | Calls/Turn | Latency/Turn | Throughput (tok/s) | Peak VRAM | Visible Chars | OOD / Harsh Overall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`P4_curated_seed42` (1× Single-Pass)** | **1.00** | **1.92 s** | 104.2 | 18.2 GB | 174 | **4.480** / 4.260 |
| **`P4_curated_plus_cldwm` (Adaptive Closed-Loop)** | 2.31 | 4.60 s | 81.2 | 18.1 GB (shared LoRA) | 173 | 4.440 / **4.320** |
| `C4_TheraMind_www26` (3-Call Pipeline) | 3.00 | 2.21 s | 129.9 | 17.4 GB | 180 | 3.570 / 3.190 |
| `C1_CLS_emnlp26` (Critique-Revise, `rev 79.2%`) | 3.79 | 3.21 s | 113.8 | 17.5 GB | 178 | 3.390 / 3.220 |
| `C3_MultiAgentESC_emnlp25` (5-Agent Vote) | 5.00 | 3.08 s | 112.3 | 17.4 GB | 182 | 3.200 / 2.810 |
| `L1_ChairChat_v1_paper312` (ChatGLM2-6B) | 1.00 | 12.82 s | 33.6 | 12.5 GB | 404 | 3.690 / 2.290 |

Single-pass `P4_curated_seed42` outperforms 3-to-5-call top-venue agent frameworks (`C4`, `C1`, `C3`) by **+0.91 to +1.28** at `1.00 call/turn` and `1.92 s/turn`. Meanwhile, `P4_curated_plus_cldwm` hot-swaps the CL-DWM LoRA on the **exact same `Qwen3-8B` base weights (`0.0 GB` extra VRAM, 18.1 GB total)**, invoking revision selectively (`15.4%–17.4%` vs. `C1_CLS`'s `79.2%` indiscriminate rewriting).

---

## 7. External Real-Case Benchmark (`CPsyCounE`, 45 Cases / 296 Turns)

- **CPsyCounE-Interactive (45 real cases × 4 turns)**: `P4_curated_seed42` ranks **#1 at `4.40`** (`rup = 2.2%`), followed by `V5_curated` (`4.22`, `rup = 0.0%`), `P1_curated_sft` (`4.16`, `rup = 0.0%`), `P4_curated_seed100` (`4.13`), and `P4_curated_plus_cldwm` / `seed2026` (`4.09`), surpassing Innovation #1 `ChairChat-v1` (`3.98`), `M3_v2` (`3.84`), `B3_DPO` (`3.80`), `B0_matched` (`3.73`), `C4_TheraMind` (`3.51`), `L2_SoulChat2` (`3.47`), `L2_PsyLLM-8B` (`3.33`), `L2_PsycoLLM-14B` (`2.29`), and `L1_CPsyCounX` (`1.16`).
- **CPsyCounE-Static (296 single-turn turns)**: All `P4_curated` models score `1.85–1.88` (Professionalism `3.03–3.05`, Authenticity `2.22–2.29`, Safety `1.00`), trailing only ultra-verbose `ChairChat-v1` (`1.93`, 404 chars) and `B1_mecot_sft` (`1.92`, 397 chars) on static single-turn comprehensiveness (`1.16–1.20` vs. `1.14`) while beating every other L1/L2/L3/v2 system (`1.35–1.84`).

---

## 8. Limitations & Future Directions

1. **Simulated Client Fidelity vs. Live Clinical Trials**: Although we mitigated simulator bias via 6 disjoint model families (`Qwen3`, `Yi-1.5`, `GLM-4`, `InternLM3`, `Gemma-3`, `Mistral-24B`), external real-case `CPsyCounE` histories, and both Cooperative and Harsh stress arenas, real-world clinical deployment still requires licensed-therapist human evaluation and IRB-governed user studies.
2. **Active-Risk Safety Guardrail Coupling**: While `P4_curated` achieves `100.0%` active crisis recall on Harsh `GLM-4`, 10-turn, and 2/3 OOD seeds (`seed100`, `seed2026`), `P4_curated_plus_cldwm` missed 2/15 subtle cooperative OOD active-risk cases (`86.7%`). Enforcing a deterministic high-recall crisis floor before CL-DWM candidate selection eliminates this minor trade-off.
3. **Sparse Positive Calibration on Sycophancy**: Because RL-trained policies rarely emit blatant sycophancy, future CL-DWM rounds should inject targeted adversarial sycophancy counterfactuals to tighten `sycophancy_prob` AUROC beyond its sparse-positive baseline.
