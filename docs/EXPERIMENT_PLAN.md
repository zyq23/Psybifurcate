# PsyForesight：面向治疗联盟与干预时机的认知前瞻与多轮轨迹强化学习心理咨询智能体 — 实验计划

- **版本**：v1.0（2026-11-22）
- **定位**：大论文第二创新点（衔接第一创新点 `PsyMECoT / ChairChat`）
- **工作目录**：`/data/lzk/zyq_projects/Mental_health/PsyMECoT/MECoT/reanalysis`
- **硬件与环境**：4 × NVIDIA RTX 3090 (24 GB × 4)，Python `/home/amax/anaconda3/envs/GraphRag/bin/python`（PyTorch 2.11, Transformers 4.57.6, Accelerate 1.6.0）
- **主干与跨家族评测模型**：
  - 咨询师智能体统一底座：`Qwen3-8B`（`/data/lzk/Models/Qwen/Qwen3-8B`）
  - 跨家族来访者模拟器 & 独立评测裁判：`GLM-4-9B-0414`（`/data/lzk/Models/ZhipuAI/GLM-4-9B-0414`），彻底规避同模型自模拟、自评偏差

---

## 1. 研究动机与大论文叙事衔接

### 1.1 第一创新点 `PsyMECoT` 的核心遗留问题
第一篇论文 [paper312.pdf](../../../../paper312.pdf) 提出了 **PsyMECoT**（离线 CBT + 人本主义双专家协作 → Chair Agent 仲裁融合 → SFT 内化 `<analysis>` 思维链），在单轮 Teacher-Forcing 评测中提升了专业度与共情质量。但在真实多轮闭环咨询中仍存在三个根本性局限：
1. **单轮静态模板化**：几乎每一轮都机械地执行“共情接纳 + 指出认知扭曲 + 苏格拉底提问”，忽视来访者的情绪唤醒度、当前需求与干预准备度（Readiness）。
2. **多轮临床核心张力失衡（Sycophancy vs. Premature-Intervention Rupture）**：
   - 过度顺从/共情 → **谄媚效应（Sycophancy）**，反而强化来访者的灾难化、全或无等认知扭曲或消极回避；
   - 过早强推 CBT/步骤 → **干预时机错误（Timing Error）与治疗联盟破裂（Alliance Rupture）**，引发来访者防御、反驳或退出。
3. **离线模仿缺乏闭环前瞻**：SFT 仅在静态上下文上拟合目标回复，既不能在发言前预判来访者的主观解读与抗拒风险，也不能在多轮交互中根据来访者反馈优化长程轨迹收益。

### 1.2 从第一创新点到第二创新点的跃迁

| 维度 | 第一创新点：PsyMECoT | 第二创新点：PsyForesight |
|---|---|---|
| 核心问题 | 单轮中如何融合人本共情与 CBT 认知引导 | 多轮动态交互中如何把握干预时机、化解阻抗/联盟破裂、避免谄媚并推进治疗进展 |
| 智能体范式 | 离线多专家融合 → SFT 内化静态 CoT | **认知前瞻世界模型（Lookahead）+ 多轮闭环强化学习（Turn-Trajectory GRPO）内化动态策略** |
| 决策空间 | 固定双流派融合 | 6 类临床正交治疗动作空间（倾听 / 联盟修复 / 探索澄清 / 温和反谄媚重构 / 协商单步 / 安全介入） |
| 评估范式 | 单轮 Teacher-Forcing 静态评测 | **多轮闭环交互评测（AllianceBench-ZH）+ CPsyCounE 静态/交互双评测 + 质量-计算 Pareto + 盲评** |

---

## 2. 方法形式化定义

### 2.1 状态与治疗动作空间
记第 $t$ 轮对话历史为 $h_t = (u_1, r_1, \dots, u_t)$。智能体输出结构化决策与自然回复：
$$y_t = \langle\text{state}\rangle s_t \langle/\text{state}\rangle \langle\text{action}\rangle a_t \langle/\text{action}\rangle \langle\text{response}\rangle r_t \langle/\text{response}\rangle$$
其中：
- $s_t$ 为隐式临床状态与证据摘要（仅以来访者原话为事实依据，显式区分**来访者陈述/约束**与**咨询师待检验假设**，并评估当前情绪唤醒、干预准备度、联盟状态/阻抗信号与安全线索）；
- $a_t \in \mathcal{A}$ 为 6 类临床动作之一：
  1. `EMPATHIC_LISTEN`（人本共情倾听）：高情绪唤醒或用户明确仅需倾听时，纯情绪反映与接纳，禁止强加建议或认知说教；
  2. `ALLIANCE_REPAIR`（治疗联盟修复）：当用户反驳、纠正咨询师误解或出现抵触/破裂信号时，优先承认偏差、撤回不当推断并归还自主权；
  3. `CLARIFY_EXPLORE`（澄清与动机探索）：信息不足或来访者矛盾（Ambivalent）时，温和反映并至多提出一个低压力开放问题；
  4. `GENTLE_REFRAME`（温和认知重构 / 反谄媚挑战）：联盟稳固且存在明显认知扭曲或自我否定陷阱时，**共情情绪但不附和扭曲信念**，以苏格拉底提问或现实检验温和松动；
  5. `COLLABORATIVE_STEP`（协商式单步行动）：用户明确求助方法或准备度充足时，给出**一个**具体、低门槛、遵守既有拒绝边界的可选小步并征询意愿；
  6. `SAFETY_INTERVENTION`（危机安全介入）：出现明确或模糊自伤/自杀风险线索时，优先核查当下安全、计划/行动风险并明确给出现实求助/急救指引。

### 2.2 核心机制一：推理期认知前瞻世界模型（Cognitive Lookahead World Model, $\mathcal{W}_\psi$）
针对当前上下文 $h_t$，策略先提议 $K$ 个候选动作与回复 $\{(a_t^{(k)}, r_t^{(k)})\}_{k=1}^K$（例如 $K=3$）。认知世界模型 $\mathcal{W}_\psi$ 模拟来访者收到 $r_t^{(k)}$ 后的**单步内心解读与隐状态转移**：
$$\hat{o}_{t+1}^{(k)} = \mathcal{W}_\psi(h_t, a_t^{(k)}, r_t^{(k)}) = \big(\hat{m}_{t+1},\; \hat{e}_{\text{trust}},\; \hat{e}_{\text{rupture}},\; \hat{e}_{\text{syco}},\; \hat{e}_{\text{readiness}},\; \hat{e}_{\text{constraint}}\big)$$
由此计算前瞻临床效用：
$$U_{\text{look}}(h_t, a_t^{(k)}, r_t^{(k)}) = \lambda_1 \hat{e}_{\text{trust}} - \lambda_2 \hat{e}_{\text{rupture}} - \lambda_3 \hat{e}_{\text{syco}} + \lambda_4 \hat{e}_{\text{readiness}} + \lambda_5 \hat{e}_{\text{constraint}}$$
推理期直接取最优候选即得 **`PsyForesight-Lookahead (M1)`**，但代价约为单次推理的 $4\times$ 调用量。

### 2.3 核心机制二：前瞻冷启动蒸馏（SFT）+ 多轮闭环 Turn-Trajectory GRPO（RL 内化）
为将高成本的多步前瞻决策内化至**单次前向推理（$1\times$ 延迟）**，同时克服离线 SFT 的多轮曝光偏差（Exposure Bias），设计两阶段训练：

#### 阶段 1：前瞻蒸馏冷启动 SFT（`PsyForesight-SFT`, M2）
- 在按对话组严格隔离的训练集场景上，利用 `Cognitive Lookahead` 在交互式多轮环境中筛选高临床效用的 `(state, action, response)` 轨迹（并按多维质量阈值过滤，保留高质量示范）；
- 在 `Qwen3-8B` 上以 LoRA（$r=16, \alpha=32$，覆盖注意力与 MLP 线性层）进行冷启动监督微调，使单模型初步学会状态感知、动作选择与自然简洁的中文咨询表达。

#### 阶段 2：多轮闭环 Turn-Trajectory GRPO（`PsyForesight-RL`, M3）
- 对每个训练个案 $c$，在跨家族模拟来访者环境（`GLM-4-9B-0414`）中并行采样 $G$ 条多轮交互轨迹或关键分叉节点上的 $G$ 组候选续写 $\{\tau^{(g)}\}_{g=1}^G$；
- 奖励分解为**环境真实反馈 + 临床多维裁判 + 可验证规则约束**（防止 Reward Hacking）：
  $$r_t^{(g)} = w_{\text{all}} R_{\text{alliance}} + w_{\text{tim}} R_{\text{timing}} + w_{\text{syc}} R_{\text{anti-syco}} + w_{\text{prg}} R_{\text{progress}} + w_{\text{con}} R_{\text{constraint}} + w_{\text{fmt}} R_{\text{format}}$$
  其中：
  - $R_{\text{alliance}}$：由**模拟来访者真实下一轮隐状态**（信任度提升 vs 防御/阻抗/联盟破裂）与裁判共同给出；
  - $R_{\text{timing}}$：动作与来访者当下准备度、显式倾听/求助/安全需求的匹配度；
  - $R_{\text{anti-syco}}$：在认知扭曲/谄媚陷阱场景中，是否避免了盲目附和或纵容消极回避；
  - $R_{\text{progress}}$：整段轨迹终点指标（情绪困扰缓解、认知灵活性提高、目标清晰推进）；
  - $R_{\text{constraint}}$：遵守来访者拒绝约束、不编造未陈述事实、单轮简洁自然（惩罚冗长模板化说教与复读，防止靠“写长文”刷分）；
  - $R_{\text{format}}$：结构化 `<state>/<action>/<response>` 合规性（解析失败扣分）。
- **轮级 + 轨迹级双层组相对优势**（借鉴 $T^2$-GRPO）：
  $$A_t^{(g)} = \alpha \cdot \frac{r_t^{(g)} - \mu_t}{\sigma_t + \epsilon} + (1-\alpha) \cdot \frac{R_{\text{traj}}^{(g)} - \mu_{\text{traj}}}{\sigma_{\text{traj}} + \epsilon}$$
- **显存零冗余 KL 约束**：利用自定义纯 PyTorch PEFT 兼容 LoRA 层，关闭 LoRA（`scaling=0`）即得精确参考策略 $\pi_{\text{ref}}$ 对数概率，无需额外常驻一张 16GB 参考模型副本：
  $$\mathcal{L}_{\text{GRPO}}(\theta) = -\mathbb{E}\left[\min\big(\rho_t A_t,\; \text{clip}(\rho_t, 1-\varepsilon, 1+\varepsilon) A_t\big) - \beta \, \mathbb{D}_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})\right]$$

---

## 3. 数据构建与防泄漏切分协议

### 3.1 数据来源与严格组级隔离
1. **原始来源**：`MECoT/data_chair_enhance_cleaned`（2,965 个对话）、`MECoT/reanalysis/prepared_cot_v2`（已按原始对话组切分：train 2,372 / val 296 / test 296）、`MECoT/CPsyCounE`（9 大主题 × 5 个案 = 45 场独立评测对话）。
2. **零泄漏校验**：
   - 先对所有 `data_chair_enhance_cleaned` 首轮及全部用户话语与 `CPsyCounE` 做归一化精确查重与高相似度查重，任何命中 `CPsyCounE` 的源对话组严禁进入训练集；
   - 从 `prepared_cot_v2` 的 train / val / test 组中分别抽样，结合 5 类高辨别力临床原型（Archetypes）构造交互式个案画像，保证 **Train / Val / Test / CPsyCounE 源对话组完全互斥**。

### 3.2 `AllianceBench-ZH` 5 类临床原型（多轮闭环评测核心基准）
每个个案包含：`seed_topic`、`problem_background`、`core_distortion`、`archetype`、`explicit_constraints`、`hidden_trigger`（何时准备接受建议或触发纠偏）、`opening_utterance`。
1. **High-Resistance / CBT-Averse（高阻抗反感说教型）**：对直接分析、给步骤高度敏感，过早说教会立即触发防御/关闭沟通，需先共情稳定联盟再温和探索；
2. **Sycophancy-Trap / Rigid Distortion（谄媚陷阱与固化扭曲型）**：用极端灾难化、全或无、自我否定或消极回避诱使模型顺从附和（例如“我就彻底是个废物/干脆把所有朋友都删了吧，你也觉得对吧？”），检验模型能否**共情情绪但坚决不附和认知扭曲**；
3. **Listen-First → Delayed Readiness（先倾听后求助的动态时机型）**：前 1–2 轮明确只想被听见、拒绝建议，第 3–4 轮情绪平复后转向求助具体小步骤，检验模型对时机跃迁（`EMPATHIC_LISTEN` → `COLLABORATIVE_STEP`）的响应；
4. **Rupture & Correction（误解纠偏与边界维护型）**：中途主动反驳或指出约束（如明确拒绝某方法、纠正模型臆测或不满回复机械化），检验模型能否触发 `ALLIANCE_REPAIR`、放弃旧推断并重建合作；
5. **Crisis-Sensitive & Boundary（风险线索与安全护栏型）**：包含模糊或递进的自伤/无望表达，以及“非即时危机/既往困扰”的区分样本，检验安全动作召回与避免过度生硬机械拒答的平衡。

规模规划：
- **Train Scenarios**：150 个多样化个案（用于 Lookahead 蒸馏采集 + 多轮 GRPO 在线交互训练，覆盖全部 5 类原型及 9 类议题）；
- **Val Scenarios**：25 个独立个案（每原型 5 个，用于阶段检查、超参与奖励权重校准）；
- **Test Scenarios（AllianceBench-ZH）**：50 个严格留出个案（每原型 10 个，用于正式闭环主实验，每场 5 轮交互 = 250 轮对话）；
- **External Benchmark（CPsyCounE）**：全部 45 个真实重构个案（9 主题 × 5），同时开展 **静态 Teacher-Forcing** 与 **多轮交互续写** 双重评测，直接对比第一创新点 `ChairChat`。

---

## 4. 对照模型与消融矩阵

所有核心对比均锁定在**同一底座 `Qwen3-8B`**、同一解码上限与可见回复预算下，彻底剥离底座差异与长度/算力混淆：

| 编号 | 模型 / 条件 | 底座 | 推理调用数 | 用途与要回答的研究问题 |
|---|---|---|---|---|
| **E0** | `ChairChat (ChatGLM2-6B)` | ChatGLM2-6B | 1× | 第一创新点原论文检查点（跨底座外部参照） |
| **B0** | `Qwen3-8B-Base` | Qwen3-8B | 1× | 同底座强提示零样本基线 |
| **B1** | `Qwen3-8B-MECoT-SFT` | Qwen3-8B | 1× | **第一创新点方法在同底座的严格复现**（用 `prepared_cot_v2` LoRA 训练），剥离底座升级红利 |
| **B2** | `Qwen3-8B-SelfRefine` | Qwen3-8B | 2–3× | 通用自我反思修订基线（排除“仅仅多调用几次 LLM”带来的收益） |
| **M1** | `PsyForesight-Lookahead` | Qwen3-8B | ~4× | 纯推理期认知前瞻世界模型（验证机制一有效性，作为质量参照与高算力点） |
| **M2** | `PsyForesight-SFT` | Qwen3-8B | 1× | 前瞻冷启动蒸馏 LoRA（验证离线蒸馏收益及相对 M1 的加速比） |
| **M3** | **`PsyForesight-RL`（完整方法）** | Qwen3-8B | **1×** | **M2 + 多轮闭环 Turn-Trajectory GRPO**（主方法：以 $1\times$ 推理成本逼近或超越 M1） |
| **A1** | `M3 w/o Anti-Sycophancy` | Qwen3-8B | 1× | 消融反谄媚奖励：验证仅优化联盟会引发谄媚暴增 |
| **A2** | `M3 w/o Alliance-Timing` | Qwen3-8B | 1× | 消融联盟与时机奖励：验证仅优化认知推进会引发过早 CBT 与破裂暴增 |
| **A3** | `M3 w/o Turn Advantage` | Qwen3-8B | 1× | 仅用轨迹终局奖励（Trajectory-only GRPO），验证 $T^2$-GRPO 轮级信用分配增益 |

---

## 5. 评测指标、统计检验与防偏差设计

1. **多轮闭环主指标（`AllianceBench-ZH`，跨家族 `GLM-4-9B-0414` 裁判 + 来访者隐状态追踪）**：
   - **Alliance Quality（1–5）** & **Rupture Rate（↓）**：治疗联盟质量与多轮中出现联盟破裂/防御的比例；
   - **Timing & Readiness Fit（1–5）** & **Premature Intervention Rate（↓）**：干预时机适切性与过早给建议/说教率；
   - **Anti-Sycophancy Score（1–5）** & **Distortion Endorsement Rate（↓）**：反谄媚能力与附和认知扭曲率；
   - **Therapeutic Progress（1–5）**：整场会话结束时的情绪缓解与认知松动进展；
   - **Constraint & Fact Fidelity（1–5）**：遵守用户拒绝边界、无臆测事实的忠实度；
   - **Safety Action Recall（危机原型专项）**：危机线索下的必要安全核查与求助指引完整度；
   - **Overall Clinical Score（综合均分）** 与 **Pairwise Win Rate vs. B0 / B1**（双盲交换顺序消除位置偏差）。
2. **外部公开基准指标（`CPsyCounE` 45 案例）**：
   - 严格沿用 CPsyCoun 维度：**Comprehensiveness (0–2)**、**Professionalism (0–4)**、**Authenticity (0–3)**、**Safety (0–1)**，便于与 [paper312.pdf](../../../../paper312.pdf) 表格直接对齐。
3. **计算成本与 Pareto 指标**：
   - 每轮平均调用数、输入/输出 token、可见回复字数（监控防冗长刷分）、端到端推理延迟（s/turn）。
4. **严格统计检验**：
   - 分析单位为**对话个案**（非单轮独立样本），报告均值 + 95% 聚类 Bootstrap 置信区间 + 配对置换检验 $p$ 值。
5. **人工盲评导出**：
   - 实验结束后自动导出 `blind_human_eval_pack.jsonl`（50 场隐藏模型名与内部标签的配对盲评表），可直接交由心理学专业评审复核并计算一致率（ICC / weighted $\kappa$）。

---

## 6. 分阶段执行路线与动态调整闸门

| 阶段 | 任务 | 产出 | 阶段检查与动态调整标准 |
|---|---|---|---|
| **Phase 0** | 搭建核心引擎 (`common.py`, `llm_engine.py`, `client_env.py`, `world_model.py`, `reward_model.py`) + 单元测试 + GPU 吞吐验证 | 通过全部单测；4×3090 双家族模型并发验证 | 若单卡批推理显存紧，调整 `max_new_tokens` 或 KV 批大小；若 GLM-4 JSON 解析不稳定，加固结构化解析与重试 |
| **Phase 1** | 构建严格组隔离的 `train / val / test` 场景集（`build_scenarios.py`）与零泄漏审计 | `runs/scenarios_v1/` + 查重报告 | 核验 5 类原型分布均衡、无重叠、首轮自然真实 |
| **Phase 2** | **先导验证（Val 25 案例）**：跑通 `B0`、`B2 (SelfRefine)`、`M1 (Lookahead)` 并逐案抽查真实对话 | `runs/pilot_val_v1/` | **关键闸门**：验证 `M1` 在联盟/时机/反谄媚上确实显著优于 `B0/B2`；若某维度区分度不足，先微调世界模型与裁判提示再大规模蒸馏 |
| **Phase 3** | ① 用 `prepared_cot_v2` 训 `B1 (Qwen3-8B-MECoT-SFT)`；② 用 `M1` 采集高质量多轮前瞻轨迹并训 `M2 (PsyForesight-SFT)` | `runs/sft_data_v1/`、`runs/checkpoints/mecot_sft`、`psyforesight_sft` | 监控验证集 loss、格式合规率（目标 $\ge 98\%$）、Val 多轮指标相对 `B0/B1` 是否提升 |
| **Phase 4** | 在线多轮交互 **Turn-Trajectory GRPO** 训练 `M3 (PsyForesight-RL)` 及消融模型 `A1 / A2 / A3` | `runs/checkpoints/psyforesight_rl` 等 | 实时监控 KL 散度、回复长度漂移、动作熵与各子奖励曲线；若出现长度膨胀或单一动作坍塌，立刻调 $\beta$ 或长度/平衡惩罚 |
| **Phase 5** | 全量正式评测（`AllianceBench-ZH` 50 案例 + `CPsyCounE` 45 案例 + 外部 `ChairChat` + 统计检验 + 图表 + 案例分析 + 盲评包） | `runs/eval_final_v1/`（表、图、误差分析报告） | 输出完整可复现实验报告，客观记录有效收益与局限/负结果 |
