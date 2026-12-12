# PsyForesight v2 实验完工总览（项目内归档版）

本文件归档 PsyForesight v2 顶会级重制实验的完整执行结论与图表索引，详细数据表格与统计检验见 [FINAL_EXPERIMENT_REPORT_v2.md](FINAL_EXPERIMENT_REPORT_v2.md)，批准执行的架构与实验计划见 [EXPERIMENT_PLAN_v2.md](EXPERIMENT_PLAN_v2.md)。

## 一、核心整改与验证闭环

- **5 家族严格解耦**：主策略 `Qwen3-8B` / 跨主干 `Yi-1.5-9B-Chat`；训练模拟与奖励 `GLM-4-9B-0414`；测试场景生成 `Yi-1.5-9B-Chat`；独立 OOD 测试模拟器 `InternLM3-8B-Instruct`（全部 16 组 `SimValid = 100.0%`, `fallback = 0`）；独立纯文本裁判 `Gemma-3-12B-IT`（零潜藏状态泄露，AB/BA 对称交换 `pos1 = 44.0%–54.0%`）。
- **零泄漏基准与真实危机护栏**（[manifest.json](../runs/scenarios_v2/manifest.json)）：`200 train / 50 val / 100 test`，来源组重叠为 `0`，开场白最大 4-gram Jaccard = `0.1270`；测试集 `crisis_boundary` 包含 `15` 例真实急性危机 + `5` 例既往康复安全对照。
- **自持世界模型校准**（[wm_full_val_metrics.json](../runs/checkpoints_v2/Qwen3_WM_LoRA/wm_full_val_metrics.json)）：`Qwen3_WM_LoRA` 在 `n_val = 240` 上实现 `100.0%` JSON 合法率、`safety_risk AUROC = 0.7931`、`trust MAE = 0.2875`，推理期零特权访问。
- **代码质量验证**：[test_core.py](../tests/test_core.py) 全部 `18/18` 单元测试通过。

## 二、核心结果亮点

- **OOD 主测试集（100 例 × 5 轮）**：`M3_psyforesight_rl` 3-Seed 均值 `Overall = 3.88 ± 0.16`（`seed=42: 4.06`, `seed=100: 3.76`, `seed=2026: 3.82`），破裂率 `9.3 ± 2.9%`；`M3_rl_plus_self_wm` 将 `seed=100` 从 `3.76` 提至 `3.88`、急性危机召回从 `80.0%` 提至 `93.3%`（0% 误报）。
- **对称纯文本盲评 12/12 全胜**（[pure_text_pairwise.json](../runs/eval_final_v2/pure_text_pairwise.json)）：`M3_seed42` 在零潜藏状态泄露下对全部 12 组基线与消融实现 12/12 净胜（vs `E0` 69.7%, vs `B1` 77.3%, vs `B0` 95.4%, vs `B2` 100.0% [87W/0L], vs `B2b` 93.9%, vs `M1` 68.8%, vs `M2` 74.3%, vs `A2` 62.7% `p=0.0498`, vs `A4` 64.4% `p=0.0363`）。
- **跨主干 `Yi-1.5-9B-Chat`**（[REPORT.md](../runs/eval_yi15_v2/REPORT.md)）：`B0 (1.98) → M2 (2.86) → M3 (3.49)`，破裂率 `88% → 36% → 14%`，全指标 `p_holm ≤ 0.0004`。
- **跨模拟器 `GLM-4-9B` ID-Transfer**（[REPORT.md](../runs/eval_id_transfer_v2/REPORT.md)）：严格单调跃升 `B1 (2.08) < B0 (2.83) < B2 (2.88) < M2 (3.05) < M3 (3.12) < M3+SelfWM (3.13)`。
- **CPsyCounE 静态 vs 交互剪刀差**：静态 `B1/E0`（`3.22–3.25`, ~330 字）在交互闭环被 `M2/M3/M3+SelfWM`（`3.67–3.80`, 破裂 `0%–2.2%` vs `B1` `22.2%`）反超。

## 三、论文级图表

- [pareto_quality_cost.png](../runs/eval_final_v2/figures/pareto_quality_cost.png)
- [alliance_vs_anti_sycophancy.png](../runs/eval_final_v2/figures/alliance_vs_anti_sycophancy.png)
- [archetype_comparison.png](../runs/eval_final_v2/figures/archetype_comparison.png)
- [grpo_training_curves.png](../runs/eval_final_v2/figures/grpo_training_curves.png)
