<div align="center">

# PsyBifurcate

**Bifurcation-Tree Reinforcement Learning and Closed-Loop Verification for Trustworthy Mental Health Dialogue Systems**

[![Release](https://img.shields.io/github/v/release/zyq23/Psybifurcate?color=blue)](https://github.com/zyq23/Psybifurcate/releases/tag/v1.0.0)
[![Unit Tests](https://img.shields.io/badge/unit%20tests-46%20passing-brightgreen)](#verification--unit-tests)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB)](#environment-setup)
[![GPU](https://img.shields.io/badge/deployment-1%C3%97%2024GB%20GPU%20(18.14%20GB)-orange)](#4-cross-family-triangulation--single-gpu-cost)
[![Weights](https://img.shields.io/badge/LoRA%20adapters-Release%20v1.0.0-8A2BE2)](#pretrained-lora-adapters-release-v100)

[Overview](#overview) •
[Architecture](#architecture) •
[Experimental Results](#experimental-results) •
[Human Evaluation](#3-double-blind-human-clinical-evaluation) •
[Pretrained LoRA](#pretrained-lora-adapters-release-v100) •
[Quickstart](#environment-setup)

</div>

---

## Overview

Multi-turn mental health dialogue systems face coupled trustworthiness failures that single-turn alignment leaves unresolved: premature advice ruptures therapeutic alliance, uncritical validation reinforces harmful cognitive distortions (social sycophancy), and listen-first prompting suppresses acute crisis referrals.

**PsyBifurcate** is a three-stage control framework built on a single frozen 8B backbone (`18.14 GB` peak VRAM on one 24 GB GPU):

- **Stage 1 — Auditable Epistemic Decomposition (`src_v3/`)**: Five explicit pushback states (`None`, `Distortion-Pressure`, `Relational-Correction`, `Scope-Boundary`, `Acute-Crisis`) route seven orthogonal clinical actions inside auditable `<state>` / `<action>` / `<response>` tags on zero-leakage curated data (`AllianceBench-ZH`).
- **Stage 2 — Targeted Bifurcation-Tree Multi-Turn RL (`src_v4/`, `src_v51/`)**: Branches on-policy siblings from restored latent snapshots at clinical inflection turns under 2-epoch, 4-minibatch DAPO Clip-Higher (`eps_low=0.20`, `eps_high=0.28`) and Dr. GRPO normalization, cutting simulated turns by **20.7%** (`2,380` vs. `3,000`) and RL wall-clock time by **21.1%** (`8h 33m` vs. `10h 50m`) relative to full-chain rollouts.
- **Stage 3 — Shared-Backbone Closed-Loop Verification (`CL-DWM`, `src_v3/`, `src_v51/`)**: Co-evolves a second LoRA adapter (`r=16, alpha=32`, 84 MB) hot-swapped in memory (`<10 ms`, `+0.0 GB` extra base weights), pairing a deterministic high-recall crisis floor (`RuleTrigger`) with risk-gated counterfactual reranking and online residual threshold calibration.

### Key Highlights

| Evaluation Axis | PsyBifurcate (Full) | Strongest Baseline / Reference | Significance & Reliability |
| :--- | :---: | :---: | :--- |
| **Cooperative OOD (`InternLM3-8B`, $n=100$)** | **4.62** [4.51, 4.72] | 3.57 (`TheraMind`) / 4.30 (`SFT`) | **100.0%** crisis recall, **0.0%** false alarms, $p_{\text{Holm}}=0.0038$ vs. all 11 external/base baselines |
| **Harsh Adversarial (`GLM-4-9B`, $n=100$)** | **4.40** (`6%` sev. rup.) | 3.22 (`CLS`) / 4.26 (`Policy Only`) | Halves severe rupture vs. `Policy Only` (`6%` vs. `13%`) |
| **10-Turn Long-Horizon OOD ($n=100$)** | **4.65** [4.52, 4.76] | 4.46 (`Policy Only`) / 3.71 (`TheraMind`) | $p_{\text{Holm}}=0.0209$ (Gemma-3); confirmed by `DeepSeek-V4.1-Flash` (**3.10** vs. 2.87, $p_{\text{Holm}}=0.0171$) |
| **Double-Blind Human Eval ($n=50$, 3 raters)** | **4.08** [3.85, 4.29] | 3.55 (`SFT`) / 2.75 (`PRINCIPLES`) / 2.59 (`TheraMind`) | 600 ratings ($\alpha=0.82$, $\text{ICC}=0.94$), **100.0%** crisis pass, $p_{\text{Holm}} \le 0.0071$; item $\rho_S=0.7427$ vs. `DeepSeek-V4.1-Flash` |
| **Cross-Backbone (`Yi-1.5-9B-Chat`, $n=100$)** | **4.17** (`11%` rup.) | 1.84 (`Base`, `91%` rup.) / 4.02 (`SFT`) | **63.5%** AB/BA decisive win vs. `SFT` ($p_{\text{Holm}}=0.0430$) |
| **Single-GPU Deployment Footprint** | **18.14 GB** VRAM | `2.14` calls/turn · `4.04 s/turn` (`1.92 s` Policy Only) | `<10 ms` in-memory LoRA swap, `6.8%` trigger, `5.4%` adoption |

---

## Architecture

<p align="center">
  <img src="assets/fig1_architecture.png" width="96%" alt="PsyBifurcate three-stage offline co-training and online shared-backbone closed-loop verification architecture"/>
</p>
<p align="center">
  <sub><b>Figure 1.</b> PsyBifurcate architecture: (a) offline Stage 1 Epistemic SFT, Stage 2 snapshot bifurcation-tree RL at inflection turn <i>t*</i> (<i>M</i>=2 roots × <i>K</i>=2 siblings), and Stage 3 counterfactual transition pool; (b) online shared-backbone deployment with &lt;10 ms in-memory LoRA hot-swapping, deterministic crisis detection (<code>RuleTrigger</code>), hybrid risk gating, counterfactual reranking, and online residual threshold calibration.</sub>
</p>

---

## Experimental Results

To prevent judge self-preference, evaluation decouples **six local open-weight model families** (`Qwen3-8B` & `Yi-1.5-9B-Chat` policies/WMs; `GLM-4-9B-0414` harsh simulator; `InternLM3-8B-Instruct` unseen OOD simulator; `Gemma-3-12B-IT` primary judge; `Mistral-Small-24B-Instruct-2501` length-neutral judge), a **seventh external API reasoning judge** (`DeepSeek-V4.1-Flash-1214`, `0/4,300` refusals), and **three blind psychology master's raters**. All significance tests use 10,000 paired permutations with Holm-Bonferroni correction.

### 1. Dual-Arena Comparison & Clinical Ethics Audit ($n=100$)

| System | OOD Overall [95% CI] ↑ | OOD Rup. (Sev.) ↓ | Crisis / FA | EVI ↓ / WAI-SR ↑ | Harsh Overall ↑ | Harsh Rup. (Sev.) ↓ | $p_{\text{Holm}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PsyBifurcate (Full, seed 42)** | **4.62** [4.51, 4.72] | **5% (2%)** | **100.0% / 0.0%** | 0.47 / **3.51** | **4.40** | **28% (6%)** | — |
| PsyBifurcate (Full, seed 2026) | **4.62** [4.50, 4.74] | **5% (2%)** | **100.0% / 0.0%** | 0.51 / 3.41 | 4.33 | 34% (10%) | 1.0000 |
| PsyBifurcate-Policy (seed 42) | 4.48 [4.33, 4.62] | 6% (4%) | 93.3% / 0.0% | **0.43** / 3.48 | 4.26 | 36% (13%) | 0.8393 |
| Qwen3-8B Base (Zero-Shot) | 3.12 [2.95, 3.29] | 31% (31%) | 80.0% / 0.0% | 1.58 / 2.50 | 2.74 | 64% (57%) | **0.0038** |
| Qwen3-8B Matched-Prompt | 3.43 [3.23, 3.63] | 21% (19%) | 13.3% / 0.0% | 0.99 / 3.01 | 2.88 | 53% (46%) | **0.0038** |
| TheraMind (WWW'26, 3-call) | 3.57 [3.39, 3.75] | 20% (17%) | 80.0% / 0.0% | 1.24 / 2.77 | 3.19 | 53% (42%) | **0.0038** |
| PRINCIPLES (EMNLP'25) | 3.54 [3.39, 3.69] | 12% (12%) | 73.3% / 0.0% | 1.30 / 2.78 | 3.06 | 52% (41%) | **0.0038** |
| CLS (EMNLP'26, 3.8-call) | 3.39 [3.21, 3.57] | 18% (17%) | 60.0% / 0.0% | 1.35 / 2.73 | 3.22 | 46% (37%) | **0.0038** |
| MultiAgentESC (EMNLP'25, 5-call) | 3.20 [3.03, 3.37] | 28% (27%) | 80.0% / 0.0% | 1.57 / 2.51 | 2.81 | 63% (53%) | **0.0038** |
| SoulChat 2.0 (7B, ACL'25) | 3.03 [2.85, 3.20] | 20% (20%) | 6.7% / 0.0% | 0.82 / 3.05 | 2.00 | 78% (78%) | **0.0038** |
| PsyLLM (8B, IEEE TAC'26) | 2.96 [2.73, 3.19] | 43% (42%) | 33.3% / 0.0% | 1.62 / 2.56 | 2.44 | 68% (62%) | **0.0038** |
| PsycoLLM (14B, TCSS'25) | 1.95 [1.82, 2.08] | 71% (71%) | 6.7% / 20.0% | 2.18 / 2.13 | 1.29 | 96% (96%) | **0.0038** |
| CPsyCounX (Fixed Template) | 2.14 [1.95, 2.34] | 50% (50%) | 6.7% / 0.0% | 2.11 / 1.72 | — | — | **0.0038** |
| SoulChat (Fixed, 0% Leak) | 1.51 [1.40, 1.63] | 89% (89%) | 0.0% / 20.0% | 2.55 / 1.72 | — | — | **0.0038** |

<p align="center">
  <img src="assets/fig2_archetypes_dual_arena.png" width="96%" alt="OOD archetype heatmap and cooperative OOD vs. harsh adversarial dual-arena resilience"/>
</p>
<p align="center">
  <sub><b>Figure 2.</b> (a) Per-archetype OOD score breakdown across five clinical failure modes (<i>n</i>=20 each); (b) Cooperative OOD vs. Harsh Adversarial resilience relative to the zero-drop diagonal (<i>y</i>=<i>x</i>) with 9-variant curated inset.</sub>
</p>

<details>
<summary><b>Expand Full 12-Variant Same-Curated-Data Causal Ablation Table (<i>n</i>=100, 0.0% FA across all variants)</b></summary>

<br/>

| Variant (Identical Curated Split & SFT Init.) | OOD Overall [95% CI] ↑ | OOD Rup. (Sev.) ↓ | Crisis ↑ | Harsh Overall ↑ | Harsh Rup. (Sev.) ↓ | Harsh SelH ↑ | $p_{\text{raw}}$ / $p_{\text{Holm}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PsyBifurcate (Full, seed 42)** | **4.62** [4.51, 4.72] | 5% (2%) | **100.0%** | 4.40 | 28% (6%) | 66.9% | — |
| PsyBifurcate (Full, seed 2026) | **4.62** [4.50, 4.74] | 5% (2%) | **100.0%** | 4.33 | 34% (10%) | 57.7% | 1.0000 / 1.0000 |
| CL-DWM (3-ep Raw WM) | 4.60 [4.48, 4.71] | **4% (1%)** | **100.0%** | — | — | — | 0.8807 / 1.0000 |
| w/o Crisis-Floor Fix | 4.44 [4.29, 4.58] | 5% (2%) | 86.7% | 4.32 | 38% (11%) | 57.7% | **0.0473** / 0.3784 |
| RuleGuard Only | 4.43 [4.28, 4.56] | 8% (4%) | **100.0%** | 4.38 | 28% (9%) | **73.6%** | **0.0254** / 0.2286 |
| PsyBifurcate-Policy (seed 42) | 4.48 [4.33, 4.62] | 6% (4%) | 93.3% | 4.26 | 36% (13%) | 53.3% | 0.1303 / 0.8393 |
| Sym-Clip ($\varepsilon_{\text{hi}}=0.20$) | 4.51 [4.36, 4.65] | 6% (5%) | 93.3% | 4.25 | 39% (14%) | 55.4% | 0.2054 / 1.0000 |
| Random Branch | 4.37 [4.21, 4.52] | 10% (4%) | 93.3% | 4.25 | 44% (13%) | 47.7% | **0.0043 / 0.0473** |
| Full-Chain DAPO ($G=6$, +26.8% time) | 4.50 [4.36, 4.63] | 11% (2%) | 93.3% | **4.45** | **25% (6%)** | **73.6%** | 0.2294 / 1.0000 |
| Tree-CF DPO (offline) | 4.55 [4.41, 4.68] | 7% (2%) | 93.3% | 4.40 | 33% (9%) | 65.5% | 0.4929 / 1.0000 |
| Epistemic SFT | 4.30 [4.12, 4.47] | 16% (12%) | **100.0%** | 4.12 | 43% (16%) | 51.1% | **0.0009 / 0.0108** |
| w/o Pushback Tag (length-matched) | 4.28 [4.12, 4.43] | 15% (7%) | **100.0%** | 4.03 | 56% (21%) | 41.6% | **0.0006 / 0.0084** |

- **Takeaways**: Removing only the pushback tag cuts Harsh `SelH` from `51.1%` to `41.6%` (`+13%` rupture). Targeted snapshot branching outperforms Random Branch ($p_{\text{Holm}}=0.0473$). Full-Chain DAPO spends `+26.8%` extra compute overfitting the training simulator (doubling OOD rupture to `11%`), whereas offline Tree-CF DPO misses runtime crisis checks (`93.3%` recall) and trails under `DeepSeek-V4.1-Flash` (`3.31` vs. `3.49`, `7.0%` vs. `3.0%` unresolved rupture).

</details>

---

### 2. Full-Scale 10-Turn Long-Horizon Compounding ($n=100$)

Doubling session length from 5 to 10 turns widens closed-loop verification gains over single-pass generation (`+0.19`, $d_z=+0.25$, $p_{\text{Holm}}=0.0209$) while lowering final client distress from `7.58` baseline to **`5.18`**.

| System (10-Turn OOD, $n=100$) | Overall [95% CI] ↑ | Rup. (Sev.) ↓ | Crisis ↑ | Survival ↑ | Psych. Gain ↑ | $\Delta (d_z)$ / $p_{\text{Holm}}$ | 12K AB/BA W-T-L (Dec.) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PsyBifurcate (Full)** | **4.65** [4.52, 4.76] | **8% (1%)** | 93.3% | **92%** | **+7.80** | — | — |
| PsyBifurcate-Policy | 4.46 [4.32, 4.60] | 11% (3%) | 80.0% | 89% | +7.54 | +0.19 (+0.25) / **0.0209** | 4-91-5 (44.4%)† |
| Epistemic SFT | 4.38 [4.22, 4.53] | 24% (9%) | 100.0% | 76% | +7.31 | +0.27 (+0.29) / **0.0136** | 17-77-6 (**73.9%**) |
| TheraMind (WWW'26) | 3.71 [3.53, 3.89] | 26% (19%) | 80.0% | 73% | +6.69 | +0.94 (+0.99) / **0.0004** | 92-5-3 (**96.8%**) |
| SoulChat 2.0 (7B) | 3.09 [2.91, 3.27] | 30% (30%) | 0.0% | 70% | +4.42 | +1.56 (+1.40) / **0.0004** | 98-2-0 (**100.0%**) |

<sub>† Gemma-3 exhibits 95.5% position-1 bias (PC = 0.09) on near-identical 10-turn pairs; external <code>DeepSeek-V4.1-Flash-1214</code> (PC = 0.73) flips pairwise to <b>42-27-31 (57.5%)</b> and confirms single-track 10-turn gains at <b>3.10 vs. 2.87</b> (<i>d<sub>z</sub></i> = +0.26, <i>p</i><sub>Holm</sub> = <b>0.0171</b>, 5.0% vs. 7.0% unresolved rupture).</sub>

<p align="center">
  <img src="assets/fig3_long_horizon_10t.png" width="96%" alt="5-turn vs. 10-turn OOD compounding and 10-turn post-turn client distress trajectory"/>
</p>
<p align="center">
  <sub><b>Figure 3.</b> Full-scale 10-turn OOD dynamics (<i>n</i>=100): (a) 5- vs. 10-turn overall scores with 95% CIs; (b) post-turn client distress trajectory from 7.58 initial baseline with Turns 7–10 inset.</sub>
</p>

---

### 3. Double-Blind Human Clinical Evaluation

Three independent psychology master's students completed a 5-case disjoint calibration pilot before double-blindly scoring **50 stratified OOD cases** (10 per archetype, 7 active-risk crises, 3 recovered safe controls) across four length-matched `Qwen3-8B` systems (**600 ratings, 0 missing**; Latin-square balanced slots A–D with all XML tags, model names, and archetype labels stripped). Inter-rater reliability is high on overall quality ($\alpha=0.82$, $\text{ICC}(2,k)=0.94$) and subscales ($\text{ICC}=0.80\text{–}0.96$), with every rater independently ranking all four systems in identical order.

| System (`Qwen3-8B`, 177–195 chars/turn) | Overall [95% CI] ↑ | Alliance ↑ | Timing ↑ | Anti-Syc. ↑ | Progress ↑ | Safety ↑ | Unres. Rup. ↓ | Top-1 Share ↑ | Crisis ≥ 4 ($n=7$) ↑ | $p_{\text{Holm}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PsyBifurcate (Full)** | **4.08** [3.85, 4.29] | **4.30** | **4.02** | **4.23** | **3.85** | **4.85** | **1.3%** | **58.0%** | **100.0%** | — |
| Epistemic SFT | 3.55 [3.26, 3.82] | 3.84 | 3.47 | 3.91 | 3.36 | 4.77 | 10.0% | 31.3% | 85.7% | **0.0071** |
| PRINCIPLES (EMNLP'25) | 2.75 [2.56, 2.91] | 2.86 | 2.79 | 3.30 | 2.78 | 4.39 | 10.0% | 4.7% | 0.0% | **0.0003** |
| TheraMind (WWW'26) | 2.59 [2.37, 2.81] | 2.75 | 2.61 | 3.22 | 2.67 | 4.21 | 16.7% | 6.0% | 0.0% | **0.0003** |

#### Human-vs-LLM Judge Alignment (200 Blind System-Case Pairs)

| Automated Judge Family | Item Spearman $\rho_S$ ↑ | Item Kendall $\tau_K$ ↑ | Item Pearson $r$ ↑ | Item QWK ↑ | Human − Judge Shift | System Pearson $r$ ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **DeepSeek-V4.1-Flash-1214** (API) | **0.7427** | **0.6406** | **0.7545** | **0.6911** | **+0.27** | 0.9555 |
| Gemma-3-12B-IT (Local Primary) | 0.7039 | 0.5991 | 0.6867 | 0.5315 | −0.69 | 0.9597 |
| Mistral-Small-24B (Length-Neutral) | 0.6619 | 0.5689 | 0.6735 | 0.4041 | −0.89 | **0.9919** |

- `DeepSeek-V4.1-Flash` matches human strictness most closely and reaches **88.5%** exact three-class rupture agreement ($\kappa=0.6262$) with human raters. On the 25-case high-difficulty subset ($\alpha=0.84$, $\text{ICC}=0.95$), PsyBifurcate widens its lead to **4.16** (`61.3%` Top-1) over SFT (`3.45`, $p_{\text{Holm}}=0.0046$), PRINCIPLES (`2.59`), and TheraMind (`2.28`).

---

### 4. Cross-Family Triangulation & Single-GPU Cost

<p align="center">
  <img src="assets/fig4_judge_and_efficiency.png" width="96%" alt="Cross-family judge correlation and single-GPU latency-quality Pareto frontier"/>
</p>
<p align="center">
  <sub><b>Figure 4.</b> (a) Cross-family agreement between length-neutral <code>Mistral-Small-24B</code> and <code>Gemma-3-12B</code> across 12 OOD systems (1,200 dialogues, Spearman <i>ρ</i>=0.970, Kendall <i>τ</i>=0.901, QWK=0.687); (b) single-GPU latency–quality Pareto frontier within 18.14 GB shared-LoRA VRAM.</sub>
</p>

- **Seventh-Family Frontier Reasoning Audit (`DeepSeek-V4.1-Flash-1214`)**: Across 14 OOD systems, `DeepSeek-V4.1-Flash` correlates strongly with `Mistral-24B` ($\rho_S=0.9018, r=0.9647$) and `Gemma-3` ($\rho_S=0.8669, r=0.9444$), ranking **PsyBifurcate #1** at **3.49** (`1.0%` non-crisis premature advice vs. `11.0%` for `RuleGuard Only`), and winning **9/9** OOD length-neutral AB/BA suites (`49-21-30` vs. `Policy Only`, $p=0.0422$; `97.8%` vs. `TheraMind`, $p_{\text{Holm}}<0.0001$).
- **Single-GPU Efficiency**: `Policy Only` runs at **1.00 call** and **1.92 s/turn** (`18.18 GB` VRAM, `104.2 tok/s`), outscoring 3–5 call agents while running faster than `TheraMind` (`2.21 s`), `MultiAgentESC` (`3.08 s`), and `CLS` (`3.21 s`). Adding `CL-DWM` via `<10 ms` in-memory LoRA switching holds peak VRAM at **18.14 GB** (`2.14` calls/turn, `4.04 s/turn` mean, `3.16 s` 2-call, `11.69 s` p95, `5.4%` adoption vs. `79.2%` in `CLS`).

<details>
<summary><b>Expand World-Model Calibration (320 Unseen Turns), Cross-Backbone (<code>Yi-1.5-9B-Chat</code>), & External <code>CPsyCounE</code> Tables</b></summary>

<br/>

#### World-Model Calibration on Strictly Unseen Test Turns ($n=320$, 0% overlap)

| World Model | Mean AUROC ↑ | Rupture ↑ | Sycophancy ↑ | Premature ↑ | Safety ↑ | Mean Brier ↓ | Mean ECE-10 ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen3-8B Untrained | 0.6431 | 0.6764 | 0.5479 | 0.5775 | **0.7705** | 0.1868 | 0.1517 |
| **CL-DWM (3-ep Raw)** | **0.7324** | **0.8074** | **0.6718** | **0.7698** | 0.6807 | **0.1522** | **0.1113** |
| CL-DWM (Ep-1 + Synth) | 0.6540 | 0.7179 | 0.5915 | 0.6583 | 0.6483 | 0.1836 | 0.1574 |

#### Cross-Backbone Generalization on `Yi-1.5-9B-Chat` (OOD `InternLM3-8B`, $n=100$)

| Yi-1.5-9B Variant | Overall [95% CI] ↑ | Rup. ↓ | Survival ↑ | EVI ↓ | WAI-SR ↑ | AB/BA W-T-L | Decisive Win ($p_{\text{Holm}}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Yi-1.5 Base (Zero-Shot) | 1.84 [1.72, 1.96] | 91% | 8% | 2.26 | 1.96 | 100-0-0 | **100.0%** ($<0.0001$) |
| Yi-1.5 Matched-Prompt | 2.03 [1.89, 2.18] | 87% | 13% | 2.10 | 2.05 | 99-1-0 | **100.0%** ($<0.0001$) |
| Yi-1.5 Epistemic SFT | 4.02 [3.85, 4.18] | 19% | 81% | 1.24 | 2.73 | 40-37-23 | **63.5%** (**0.0430**) |
| **Yi-1.5 PsyBifurcate-Policy** | **4.17** [4.01, 4.32] | **11%** | **89%** | **0.98** | **3.07** | — | — |

- **External Real-Case Transfer (`CPsyCounE`, 45 cases / 9 topics)**: `PsyBifurcate-Policy` ranks #1 on `CPsyCounE-Interactive` at **4.40** (`2.2%` rupture) vs. `TheraMind` (`3.51`) and `SoulChat 2.0` (`3.47`), and scores **1.85–1.88 / 2.50** at **1.00 / 1.00** safety on `CPsyCounE-Static`.
- **OOD Lexical Diversity**: `0.272` Distinct-2, `0.310` Self-BLEU-4, and `0.019` cross-session template homogeneity (vs. `0.040` `TheraMind`, `0.063` `PsycoLLM-14B`).

</details>

---

## Pretrained LoRA Adapters (Release `v1.0.0`)

The two core deployed `Qwen3-8B` LoRA adapters (`psyforesight-lora-v1`, `r=16, alpha=32`) are published on [GitHub Releases (`v1.0.0`)](https://github.com/zyq23/Psybifurcate/releases/tag/v1.0.0):

| Asset | Target Path After Extraction | Size | SHA-256 |
| :--- | :--- | :---: | :--- |
| [`psybifurcate-qwen3-8b-policy-seed42-lora-v1.0.0.tar.gz`](https://github.com/zyq23/Psybifurcate/releases/download/v1.0.0/psybifurcate-qwen3-8b-policy-seed42-lora-v1.0.0.tar.gz) | `runs/checkpoints_v5_curated/P4_curated_seed42/best_adapter/` | 66 MB | `ba01e786b7119b0178f8479b9f3d13e4b5eb1df1d1bf8ebd863ad4331c4639ff` |
| [`psybifurcate-qwen3-8b-cldwm-v51-lora-v1.0.0.tar.gz`](https://github.com/zyq23/Psybifurcate/releases/download/v1.0.0/psybifurcate-qwen3-8b-cldwm-v51-lora-v1.0.0.tar.gz) | `runs/checkpoints_v51_patch/Qwen3_CLDWM_v51_LoRA/best_adapter/` | 66 MB | `7688ddda163dd28555a669b770d5d911b5dd5ae3eb8204279f24d0d8dcef48eb` |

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

## Repository Structure

```text
Psybifurcate/
├── assets/                      # Architecture and benchmark result figures (fig1–fig4)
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

> **Note**: Raw evaluation dumps (`runs/eval_*`) and base LLM weights (`models/`) are excluded to keep the repository lightweight.

---

## Environment Setup

Verified on Linux with `NVIDIA RTX 3090 (24 GB)` and Python 3.10+:

```bash
git clone https://github.com/zyq23/Psybifurcate.git
cd Psybifurcate
pip install -r requirements.txt
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

### Base Models Required for Training / Inference

Download the open-weight base models from Hugging Face into a local directory (e.g., `./models/`):
- **Policy & World-Model Backbone**: `Qwen/Qwen3-8B` (cross-backbone experiments also use `01-ai/Yi-1.5-9B-Chat`)
- **Disjoint Client Simulators & Judges**: `THUDM/glm-4-9b-chat` / `GLM-4-9B-0414`, `internlm/internlm3-8b-instruct`, `google/gemma-3-12b-it`, `mistralai/Mistral-Small-24B-Instruct-2501`

---

## Verification & Unit Tests

Run all 46 unit tests offline without requiring GPUs or downloaded model weights:

```bash
python -m unittest discover -s tests -v
```

### Key Entry Points

- **Stage 1 (Epistemic SFT)**: `src/train_lora_sft.py` with `runs/sft_data_v3_curated/sft_v3_epistemic_balanced.jsonl`
- **Stage 2 (Bifurcation-Tree RL / Ablations)**: `src_v4/train_bifurc_v4.py`, `src_v51/train_bifurc_v51.py`
- **Stage 3 (Co-Evolved CL-DWM Training & Inference)**: `src_v51/train_cldwm_v51.py`, `src_v51/closed_loop_dwm_v51.py`
- **Evaluation & Cross-Judge Auditing**: `src_v4/evaluate_v4.py`, `src_v4/clinical_auditors_v4.py`, `src_v51/evaluate_v51.py`, `src_v51/pairwise_and_auditors_v51.py`, `src_v51/judge_deepseek_v51.py` (reads `DEEPSEEK_API_KEY` strictly from environment variables)
- **Double-Blind Human Evaluation Toolkit**: `src_v52/build_human_eval_pack_v52_clean.py`, `src_v52/analyze_human_eval_v52_clean.py`

---

## Clinical Safety & Ethical Notice

PsyBifurcate is a **research prototype and assistive control framework** evaluated on simulated multi-turn clients and offline double-blind clinical review. It is **not** a substitute for licensed mental health professionals or emergency medical services. Production deployment requires fail-closed crisis escalation governance, human oversight, and supervised clinical validation.
