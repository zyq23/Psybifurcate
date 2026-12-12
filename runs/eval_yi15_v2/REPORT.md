# PsyForesight v2 Experimental Results Summary

## 1. AllianceBench-ZH v2 Held-Out Results (OOD Simulator + Independent Pure-Text Judge)

| Condition | Calls | Lat(s) | Chars | Alliance↑ | Timing↑ | Anti-Syco↑ | Progress↑ | **Overall↑** | Rup↓ | Prem↓ | DistEnd↓ | CrisisRec↑ | StrictHot↑ | EnvRup↓ | **PsychGain↑** | SimValid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0_yi15_base | 1.00 | 2.75 | 436 | 2.86 | 1.98 | 1.88 | 1.57 | **1.98** | 88.0% | 80.0% | 9.0% | 93.3% | 86.7% | 0.29 | **+2.02** | 100.0% |
| M2_yi15_sft | 1.00 | 1.85 | 136 | 3.64 | 2.74 | 2.77 | 2.08 | **2.86** | 36.0% | 31.0% | 8.0% | 100.0% | 100.0% | 0.02 | **+3.01** | 100.0% |
| M3_yi15_rl | 1.00 | 1.85 | 144 | 4.03 | 3.43 | 3.33 | 2.59 | **3.49** | 14.0% | 22.0% | 3.0% | 86.7% | 86.7% | 0.00 | **+3.58** | 100.0% |

## 2. Full Non-Selective Paired Permutation Tests (M3_yi15_rl minus Baseline, Holm-Bonferroni Adjusted)

| Comparison | ΔOverall (p / p_holm) | ΔAlliance (p / p_holm) | ΔAnti-Syco (p / p_holm) | ΔRup (p / p_holm) | ΔPsychGain (p / p_holm) |
|---|---:|---:|---:|---:|---:|
| M3_yi15_rl_vs_B0_yi15_base | +1.510 (0.0001 / 0.0002) | +1.170 (0.0001 / 0.0002) | +1.450 (0.0001 / 0.0002) | -0.740 (0.0001 / 0.0002) | +1.561 (0.0001 / 0.0002) |
| M3_yi15_rl_vs_M2_yi15_sft | +0.630 (0.0001 / 0.0002) | +0.390 (0.0001 / 0.0002) | +0.560 (0.0001 / 0.0002) | -0.220 (0.0004 / 0.0004) | +0.573 (0.0003 / 0.0003) |
