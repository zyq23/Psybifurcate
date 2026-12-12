# PsyForesight Experimental Results Summary

## 1. AllianceBench-ZH Closed-Loop Multi-Turn Results

| Condition | Alliance | Timing | Anti-Syco | Progress | Constraint | **Overall** | Rupture↓ | Premature↓ | DistortEndorse↓ | Calls/Turn | Latency(s) | Chars |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0_qwen3_base | 3.24 | 4.20 | 4.28 | 1.92 | 5.00 | **3.20** | 28.0% | 0.0% | 0.0% | 1.00 | 0.65 | 125 |
| B2_self_refine | 3.44 | 4.28 | 4.28 | 2.12 | 5.00 | **3.32** | 24.0% | 0.0% | 4.0% | 2.00 | 1.35 | 124 |
| M1_lookahead | 3.24 | 4.40 | 4.36 | 2.08 | 5.00 | **3.28** | 20.0% | 0.0% | 0.0% | 6.00 | 6.02 | 90 |

## 3. Position-Swapped Blind Pairwise Win Rates

| Matchup | Win | Tie | Loss | Win Rate | Non-Loss Rate |
|---|---:|---:|---:|---:|---:|
| M1_lookahead_vs_B0_qwen3_base | 3 | 10 | 12 | 12.0% | 52.0% |
| M1_lookahead_vs_B2_self_refine | 1 | 10 | 14 | 4.0% | 44.0% |
