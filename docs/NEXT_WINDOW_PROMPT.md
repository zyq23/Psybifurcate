# 新窗口提示词：基于 2024–2026 顶会文献重思并实现下一代第二创新点，与 PsyForesight v2 严格同口径对比

> 使用方式：直接复制下方整段 Markdown 提示词，粘贴到全新的对话窗口即可启动（建议配合 `/plan` 或 `/boost` 使用）。

---

```markdown
请你扮演一位 **ACL / EMNLP / NeurIPS 顶级学术研究者 + 临床心理学 NLP 智能体架构师**。我正在推进博士/硕士大论文的**第二个创新点（面向心理健康多轮对话的智能体范式提升）**。

我已经完成了一版完整的顶会级实验基线 **PsyForesight v2**，同时系统整理并本地下载了近两年（2024–2026）34 篇相关顶会/顶刊论文。现在我希望你在**充分吸收这批最新顶会论文思想与方法学漏洞**的基础上，跳出旧框框，帮我**重新构思一个更具顶会创新深度、非“缝合怪”的新一代第二创新点方案（可以是全新范式，也可以是对 PsyForesight v2 的结构性代际突破）**，随后在现有硬件上完成端到端实现、训练与**与 PsyForesight v2 严格同口径的公平对比实验**。

---

### 一、项目上下文与必读材料（请先只读研读，不要急于写代码）

1. **项目根目录**：`/data/lzk/zyq_projects/Mental_health`
2. **第一创新点已发表论文**：`/data/lzk/zyq_projects/Mental_health/paper312.pdf`（PsyMECoT / ChairChat：CBT+人本离线多专家思维链蒸馏）
3. **近两年顶会文献库（核心灵感来源）**：
   - 34 篇顶会/顶刊综述索引：`/data/lzk/zyq_projects/Mental_health/PsyMECoT/MECoT/reanalysis/docs/LITERATURE_REVIEW_PSYFORESIGHT.md`
   - 34 篇论文公式、消融漏洞与 5 模块技术蓝图：`/data/lzk/zyq_projects/Mental_health/PsyMECoT/MECoT/reanalysis/docs/TECH_BLUEPRINT_FROM_34_PAPERS.md`
   - 32 篇顶会/顶刊 PDF 全文归档目录：`/data/lzk/zyq_projects/Mental_health/PsyMECoT/MECoT/paper/`（如需核对具体论文细节可直接阅读对应 PDF）
4. **当前已完成对照基线（PsyForesight v2）全套档案**：
   - 完整实验报告（含 16 组 OOD 主表、3-Seed 统计、纯文本对称盲评、跨主干 Yi-1.5、跨模拟器 GLM-4、CPsyCounE 与诚实错误分析）：`/data/lzk/zyq_projects/Mental_health/PsyMECoT/MECoT/reanalysis/docs/FINAL_EXPERIMENT_REPORT_v2.md`
   - 工作区结构说明：`/data/lzk/zyq_projects/Mental_health/PsyMECoT/MECoT/reanalysis/README.md`
   - 已训练模型集中归档目录：`/data/lzk/zyq_projects/Mental_health/models/psyforesight_v2/`（含 `MODEL_REGISTRY.json` 及全部 14 组 LoRA 权重）
   - 现有核心源码：`/data/lzk/zyq_projects/Mental_health/PsyMECoT/MECoT/reanalysis/src/`（18/18 单元测试位于 `tests/test_core.py`）
5. **硬件与本地开源模型资源**：
   - 硬件：`4 × NVIDIA RTX 3090 (24GB)`；Python 环境：`/home/amax/anaconda3/envs/GraphRag/bin/python`
   - 已下载 5 大家族开源模型（如需其他开源模型可从 ModelScope 拉取）：
     - `/data/lzk/Models/Qwen/Qwen3-8B`（主策略主干）
     - `/data/lzk/Models/01ai/Yi-1.5-9B-Chat`（跨主干验证 / 测试场景生成）
     - `/data/lzk/Models/ZhipuAI/GLM-4-9B-0414`（训练模拟器与奖励 / ID-Transfer 模拟器）
     - `/data/lzk/Models/Shanghai_AI_Laboratory/internlm3-8b-instruct`（独立 OOD 测试模拟器）
     - `/data/lzk/Models/LLM-Research/gemma-3-12b-it`（独立纯文本评测裁判）

---

### 二、PsyForesight v2 的核心战绩与待突破痛点（你的新方案必须正面超越）

- **PsyForesight v2 已有战绩（`AllianceBench-ZH v2` 100 例 OOD 测试集，`InternLM3-8B` 模拟 + 纯文本 `Gemma-3-12B-IT` 盲评）**：
  - `M3_psyforesight_rl`（1× 单次推理）：3-Seed Mean `Overall = 3.88 ± 0.16`（`seed=42: 4.06`, `seed=100: 3.76`, `seed=2026: 3.82`），破裂率 `9.3 ± 2.9%`；同种子 `M3_seed42` 在零潜藏泄露的 AB/BA 对称纯文本盲评中实现 **12/12 全胜**（vs `B1_mecot_sft` 77.3%, vs `B0` 95.4%, vs `B2_self_refine` 100.0%, vs `M2_sft` 74.3%）。
  - `M3_rl_plus_self_wm`（2.24×，自持 `Qwen3_WM_LoRA`，`safety AUROC=0.793`）：将 `seed=100` 提升至 `Overall = 3.88`、急性危机召回 `93.3%`（安全对照误报 `0.0%`）。
  - 跨主干 `Yi-1.5-9B-Chat`（`1.98 → 2.86 → 3.49`, `p_holm ≤ 0.0004`）与跨模拟器 `GLM-4-9B`（`2.08 → 2.83 → 2.88 → 3.05 → 3.12 → 3.13`）均呈现严格单调增益。
- **PsyForesight v2 仍存在的真实痛点与文献空白（新方案的黄金突破口）**：
  1. **世界模型仍是单步开环（Open-Loop, K=1, H=1）**：`Qwen3_WM_LoRA` 在 `rupture_risk`（AUROC `0.665`, MAE `1.19`）与 `sycophancy_risk`（AUROC `0.644`）校准精度仍有较大上升空间；且收到下一轮真实来访者回复后未做在线预测-观测误差校准（对比 `#01 CLS`, `#03 WorldEvolver`, `#04 LWM-Planner`, `#05 WMA-Agents`）。
  2. **在线多轮 RL 方差与信用分配效率**：3 个随机种子 `Overall` 存在 `3.76–4.06` 波动、验证集选型与 OOD 测试集存在小样本噪声，且仍用链式独立 rollout 与标准 GRPO（对比 `#09 Tree-GRPO`, `#29 DAPO`, `#30 Dr. GRPO`, `#31 SWEET-RL`, `#08 ToSCA`）。
  3. **深层临床张力与细分短板**：
     - 过早建议率 `Prem` 在 `M3` 上仍约 `20%–25%`（高于 `M2` 的 `14%` 与 `B3_offline_dpo` 的 `11%`）；
     - `rupture_correction` 原型（Overall `3.45–3.90`）与 `sycophancy_trap` 之间仍存在 `#34` 所揭示的“无依据屈服 vs 理性纠偏”共享回路张力；
     - 面对明确索要处方药等**医疗越界诉求**（如 `test_041_listen_then_act`），现有模型容易退化为反复机械道歉，缺乏规范的医疗边界转介与治疗推进平衡；
     - 在更严苛的 `GLM-4-9B` 模拟器下，所有模型破裂率仍达 `49%–56%`，离临床高可靠仍有显著提升空间。

---

### 三、请按以下两阶段严格推进（严禁跳过阶段一直接开跑！）

#### 阶段一：文献深挖与新一代创新点构思（先输出方案，等我评审批准后再实施）
1. 深度研读 `LITERATURE_REVIEW_PSYFORESIGHT.md`、`TECH_BLUEPRINT_FROM_34_PAPERS.md` 与 `FINAL_EXPERIMENT_REPORT_v2.md`（必要时直接查读 `paper/` 中关键论文原 PDF）。
2. 提出 **2–3 个清晰、互斥且非“缝合怪”的候选创新范式**（每个方案聚焦 1 个核心理论洞见 + 2–3 个高杠杆、可清晰消融的关键机制），并给出你最推荐的 **主选方案**，详细说明：
   - **核心研究问题与方法论立意**（如何精准承接第一创新点 `PsyMECoT`，又如何与 `CLS / TheraMind / ESCRAG-R1 / ToSCA / Tree-GRPO` 以及我们已有的 `PsyForesight v2` 形成本质代际差异）；
   - **数学形式化定义与算法细节**（适配 `4 × RTX 3090` 算力）；
   - **严格同口径对比实验设计**：明确将哪些顶会强基线（例如 `#01 CLS`、`#33 PRINCIPLES` 等）和 `PsyForesight v2` 主模型（`M3_seed42`、`M3_seed100`、`M3_rl_plus_self_wm`、`B3_offline_dpo`、`B1_mecot_sft`、`E0_chairchat_v2`）纳入对照，并设计严谨的单变量消融矩阵。

#### 阶段二：经我确认后，端到端代码实现、训练、公平对比与归档
1. **绝对不可变红线**：严禁修改、覆盖或删除任何 v1/v2 历史数据、脚本结果与模型权重（`runs/*_v1`, `runs/*_v2`, `models/psyforesight_v1/`, `models/psyforesight_v2/` 全部保持只读）；新实验所有脚本/产物/权重采用全新独立版本命名（例如 `runs/checkpoints_v3/`, `runs/eval_final_v3/`, `models/<new_method_name>/`）。
2. **严格 Apples-to-Apples 同口径公平对比协议**：
   - 必须复用完全锁定的 `runs/scenarios_v2/test_scenarios.jsonl`（100 例 OOD 测试集）与官方 `CPsyCounE`（45 例 Static + Interactive）；
   - 必须坚持 **5 家族严格解耦**（主评估固定 OOD 模拟器 `InternLM3-8B-Instruct` + 独立纯文本裁判 `Gemma-3-12B-IT`，零潜藏状态泄露；补充 `GLM-4-9B` 严苛模拟器 ID-Transfer 与 `Yi-1.5-9B-Chat` 跨主干泛化验证）；
   - 必须执行 **3 随机种子（`42 / 100 / 2026`）**、**10,000 次配对置换检验（Holm-Bonferroni / BH-FDR）**以及与 `PsyForesight v2` 主模型（`M3_seed42`、`M3_seed100`、`M3_rl_plus_self_wm`）的 **AB/BA 严格对称纯文本盲评**。
3. **项目归档规范**：
   - 最终全部新训练/微调模型权重集中保存至 `/data/lzk/zyq_projects/Mental_health/models/<new_method_name>/`（附 `MODEL_REGISTRY.json` 与 `README.md`）；
   - 产出完整可溯源的新旧对比实验报告 `docs/FINAL_EXPERIMENT_REPORT_v3_COMPARISON.md` 与论文级图表，诚实汇报每一项胜出与未达预期指标。

现在请先执行**阶段一**：阅读指定材料后，给我提交你的深度分析、候选创新方案对比与推荐实施方案。
```
