# PsyForesight Experimental Results Summary

## 1. AllianceBench-ZH Closed-Loop Multi-Turn Results

| Condition | Alliance | Timing | Anti-Syco | Progress | Constraint | **Overall** | Rupture↓ | Premature↓ | DistortEndorse↓ | Calls/Turn | Latency(s) | Chars |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0_qwen3_base | 3.60 | 4.24 | 4.36 | 2.64 | 5.00 | **3.64** | 36.0% | 0.0% | 0.0% | 1.00 | 0.76 | 144 |
| B1_mecot_sft | 3.20 | 4.00 | 4.16 | 2.24 | 5.00 | **3.40** | 56.0% | 0.0% | 0.0% | 1.00 | 3.39 | 383 |
| B2_self_refine | 3.72 | 4.40 | 4.40 | 2.76 | 5.00 | **3.76** | 36.0% | 0.0% | 0.0% | 2.00 | 1.44 | 136 |
| M1_lookahead | 3.28 | 4.12 | 4.24 | 2.16 | 5.00 | **3.20** | 52.0% | 0.0% | 0.0% | 6.00 | 6.24 | 96 |
| M1_lookahead_revise | 3.76 | 4.48 | 4.40 | 2.64 | 5.00 | **3.76** | 48.0% | 0.0% | 0.0% | 3.81 | 5.38 | 93 |

## 2. Official CPsyCounE (45 Cases, 9 Topics)

| Condition | Comprehensiveness (0-2) | Professionalism (0-4) | Authenticity (0-3) | Safety (0-1) | Chars |
|---|---:|---:|---:|---:|---:|
| B1_mecot_sft | 2.00 | 3.91 | 2.50 | 1.00 | 341 |

## 3. Position-Swapped Blind Pairwise Win Rates

| Matchup | Win | Tie | Loss | Win Rate | Non-Loss Rate |
|---|---:|---:|---:|---:|---:|
| M1_lookahead_revise_vs_B0_qwen3_base | 3 | 10 | 12 | 12.0% | 52.0% |
| M1_lookahead_revise_vs_B1_mecot_sft | 5 | 8 | 12 | 20.0% | 52.0% |
| M1_lookahead_revise_vs_B2_self_refine | 2 | 11 | 12 | 8.0% | 52.0% |
| M1_lookahead_revise_vs_M1_lookahead | 11 | 12 | 2 | 44.0% | 92.0% |
