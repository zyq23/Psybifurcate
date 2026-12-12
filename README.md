# PsyForesight — 大论文第二创新点实验工作区

本目录为第二创新点 **PsyForesight**（面向治疗联盟与干预时机的自持认知前瞻世界模型 + 安全否决/联盟门控多轮轨迹强化学习 `SV-T²-GRPO` 心理咨询智能体）的独立代码、文档与版本化实验产物工作区。所有训练与微调模型已集中归档至上级 [models/psyforesight_v2/](../../../models/psyforesight_v2/)（亦可通过本目录软链 [models/psyforesight_v2/](models/psyforesight_v2/) 访问）。

## 核心文档索引

- **v2 顶会重制版完整实验报告（推荐首先阅读）**：[docs/FINAL_EXPERIMENT_REPORT_v2.md](docs/FINAL_EXPERIMENT_REPORT_v2.md)
- **v2 实验完工总览与图表**：[docs/WALKTHROUGH_v2.md](docs/WALKTHROUGH_v2.md)
- **v2 已批准详细实验计划**：[docs/EXPERIMENT_PLAN_v2.md](docs/EXPERIMENT_PLAN_v2.md)
- **近两年顶会论文综述（34 篇，附 `../paper/` 本地 PDF）**：[docs/LITERATURE_REVIEW_PSYFORESIGHT.md](docs/LITERATURE_REVIEW_PSYFORESIGHT.md)
- **34 篇顶会深度技术蓝图与突破作战手册**：[docs/TECH_BLUEPRINT_FROM_34_PAPERS.md](docs/TECH_BLUEPRINT_FROM_34_PAPERS.md)
- **新窗口下一代第二创新点立项与对比实验提示词**：[docs/NEXT_WINDOW_PROMPT.md](docs/NEXT_WINDOW_PROMPT.md)
- **v1 历史归档（只读）**：[docs/EXPERIMENT_PLAN.md](docs/EXPERIMENT_PLAN.md) · [docs/FINAL_EXPERIMENT_REPORT.md](docs/FINAL_EXPERIMENT_REPORT.md)

## 目录结构

```text
reanalysis/
├── README.md
├── models -> ../../../models               # 集中模型目录（psyforesight_v2/ 含 14 组正式 LoRA + MODEL_REGISTRY.json）
├── docs/
│   ├── FINAL_EXPERIMENT_REPORT_v2.md       # v2 完整实验报告（16 组 OOD + 3-Seed + 纯文本盲评 + Yi-1.5 + GLM-4 + CPsyCounE）
│   ├── EXPERIMENT_PLAN_v2.md               # v2 顶会重制方案
│   ├── WALKTHROUGH_v2.md                   # v2 完工总览与图表索引
│   ├── LITERATURE_REVIEW_PSYFORESIGHT.md   # 2024–2026 顶会文献综述（34 篇）
│   ├── TECH_BLUEPRINT_FROM_34_PAPERS.md    # 34 篇论文公式、消融漏洞与 5 模块突破蓝图
│   ├── NEXT_WINDOW_PROMPT.md               # 可直接粘贴到新窗口的下一代创新点探索与对比实验提示词
│   ├── EXPERIMENT_PLAN.md                  # v1 历史实验计划（只读）
│   └── FINAL_EXPERIMENT_REPORT.md          # v1 历史实验报告（只读）
├── src/
│   ├── common.py                           # 6 临床动作空间、结构化解析、跨轮复读/危机/英文检测与工具函数
│   ├── llm_engine.py                       # bfloat16 批推理引擎 + PEFT 兼容 LoRA + 参考策略零拷贝切换
│   ├── build_scenarios.py                  # AllianceBench-ZH v2 零泄漏组级切分与真实危机锚定构造
│   ├── client_env.py                       # 跨家族 6 维隐状态来访者交互模拟环境（支持 GLM-4 / InternLM3）
│   ├── world_model.py                      # 自持认知世界模型推理与选择性前瞻修订（零特权访问）
│   ├── train_world_model.py                # Qwen3_WM_LoRA 训练与 AUROC/MAE 校准脚本
│   ├── reward_model.py                     # SV-T²-GRPO 联盟门控/安全硬否决复合奖励与独立纯文本裁判
│   ├── collect_sft_lookahead.py            # Stage-1 前瞻轨迹采集与 SFT/DPO 数据构造
│   ├── train_lora_sft.py                   # LoRA SFT 训练器（E0 / B1 / M2 / M2_yi15）
│   ├── train_dpo.py                        # 离线 DPO 基线训练器（B3_offline_dpo）
│   ├── train_trajectory_grpo.py            # 在线多轮 SV-T²-GRPO 训练器（M3 3-Seed / A1–A4 / M3_yi15）
│   ├── evaluate_system.py                  # AllianceBench-ZH 闭环评测 + CPsyCounE 静态/交互评测
│   ├── run_pure_text_pairwise.py           # 零潜藏泄露 AB/BA 对称纯文本盲评脚本
│   ├── analyze_results.py                  # 10,000 次置换检验（Holm/BH-FDR）、220 DPI 图表与双盲人类包生成
│   ├── extract_case_studies.py             # 5 原型并排案例与诚实失败模式提取
│   └── analyze_human_eval.py               # 人类双盲评测回收统计（胜率、Cohen's κ、Krippendorff's α）
├── tests/test_core.py                      # 18/18 单元测试
├── prepared_cot_v2/ & prepared_nocot_v2/   # 第一创新点按组切分语料
└── runs/
    ├── scenarios_v2/                       # AllianceBench-ZH v2（200/50/100 零泄漏切分 + manifest.json）
    ├── sft_data_v2/                        # Stage-1 前瞻 SFT 与 DPO 偏好对数据
    ├── checkpoints_v2/                     # 全量过程检查点（正式 best_adapter 已同步至 models/psyforesight_v2/）
    ├── eval_final_v2/                      # 16 组 OOD 主测试集 + CPsyCounE + 纯文本盲评 + 图表 + 双盲人类包
    ├── eval_id_transfer_v2/                # 跨模拟器 GLM-4-9B ID-Transfer 评测（6 组）
    ├── eval_yi15_v2/                       # 跨主干 Yi-1.5-9B-Chat 泛化评测（3 组）
    └── *_v1/ & checkpoints/                # v1 历史产物（严禁修改，保持只读）
```

## 硬件与本地基础模型路径

- **硬件**：`4 × NVIDIA RTX 3090 (24GB)`，Python 环境：`/home/amax/anaconda3/envs/GraphRag/bin/python`
- **本地开源基础模型（5 大家族均已就绪）**：
  - `Qwen3-8B`：`/data/lzk/Models/Qwen/Qwen3-8B`（主策略与自持世界模型底座）
  - `Yi-1.5-9B-Chat`：`/data/lzk/Models/01ai/Yi-1.5-9B-Chat`（跨主干底座 / 测试场景生成）
  - `GLM-4-9B-0414`：`/data/lzk/Models/ZhipuAI/GLM-4-9B-0414`（训练期模拟器与奖励 / ChairChat v2 底座 / ID-Transfer 模拟器）
  - `InternLM3-8B-Instruct`：`/data/lzk/Models/Shanghai_AI_Laboratory/internlm3-8b-instruct`（独立 OOD 测试模拟器）
  - `Gemma-3-12B-IT`：`/data/lzk/Models/LLM-Research/gemma-3-12b-it`（独立纯文本评测裁判）
