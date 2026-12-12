# PsyForesight（第二创新点）34 篇顶会论文深度技术蓝图与突破作战手册

- **定位**：专为后续实验设计与代码迭代（供 **Gemini 4 Carbon** 及研究者直接阅读）编制的高密度技术参考手册。
- **信息来源**：全部公式、超参、架构细节、消融数据与局限均直接从 [paper](../../paper/) 目录下的 **34 篇 2024–2026 顶会/顶刊原文全文** 提取核验（原有 28 篇 + 新补充 6 篇关键补缺顶会：`#29 DAPO`, `#30 Dr. GRPO`, `#31 SWEET-RL`, `#32 SMART`, `#33 PRINCIPLES`, `#34 Sycophancy-vs-Rational-Updating`）。
- **对应实验背景**：[EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md) | [FINAL_EXPERIMENT_REPORT.md](FINAL_EXPERIMENT_REPORT.md) | [LITERATURE_REVIEW_PSYFORESIGHT.md](LITERATURE_REVIEW_PSYFORESIGHT.md)

---

## 0. 给实验执行模型（Gemini 4 Carbon）的阅读与防跑偏约束

1. **硬件与底座硬边界**：`4 × NVIDIA RTX 3090 (24GB × 4)`；咨询师统一底座 `Qwen3-8B`（LoRA）；跨家族来访者环境与裁判 `GLM-4-9B-0414`（严禁同家族自评以防 Preference Leakage）。
2. **严禁做成“缝合怪（Kitchen-Sink）”**：本手册提供的是**可插拔的精准技术弹药**与**明确的文献盲点**，切忌把树搜索、RAG、多智能体辩论、记忆库等全部堆叠到一个系统里。每次只围绕 **PsyForesight 的核心叙事（认知前瞻世界模型 × 多轮闭环 RL 内化 × 反谄媚与联盟修复的选择性平衡）** 挑选 2–3 项高杠杆改动，并做好严格单变量消融。
3. **当前基线诊断（来自 `FINAL_EXPERIMENT_REPORT.md`）**：
   - 已有强亮点：`M3`（1× 延迟）以 `p=0.0002` 碾压创新点 1 `B1_mecot_sft`（破裂率 `32% vs 74%`，`PsychGain +3.88 vs -1.24`）；`M3+Lookahead` 达到全场最高（Overall `3.86`，`PsychGain +5.86`，结果锚定严格对称盲评 `6/6` 统计显著胜出）。
   - **亟待突破的 4 大硬痛点**：
     1. **`rupture_correction` 原型破裂率仍高达 70%–90%**（`M3`: 90%，`M3+Lookahead`: 80%），纠偏轮次过于保守停留在 `CLARIFY_EXPLORE`，且与 `sycophancy_trap` 存在隐性权衡；
     2. **在线 GRPO 仅训 16–24 步且存在熵坍缩与安全-推进权衡**（`A1` 动作熵骤降至 `0.51`、`GENTLE_REFRAME` 归零；`A2` 揭示阶段权衡）；
     3. **推理期 `M1_lookahead_revise` 是开环、单草稿修订，且与 EMNLP 2026 主会 `#01 CLS` 存在表面相似风险**，必须实现明确的结构性超越并把 CLS 纳入强基线对比；
     4. **跨家族模拟环境的临床理论背书与静态 `CPsyCounE` 长度-专业度张力**仍需更严谨的顶会级方法学支撑。

---

## 1. 面向 PsyForesight 的「五大模块突破作战图」

下表将 34 篇顶会的核心技术直接映射到 `PsyForesight` 的 5 大模块，标注建议动作（`[直接吸收]` / `[核心突破]` / `[强基线复现]` / `[避坑警示]`）：

| PsyForesight 模块 | 最核心对标顶会论文 | 现有顶会的硬伤/盲点 | PsyForesight 建议落地升级（适配 4×3090） |
|---|---|---|---|
| **模块一：认知前瞻世界模型 (`world_model.py`)** | `#01 CLS (EMNLP'26)`<br>`#02 ITP (EMNLP'26)`<br>`#03 WorldEvolver (EMNLP'26F)`<br>`#04 LWM-Planner (AISTATS'26)`<br>`#05 WMA-Agents (ICLR'25)`<br>`#06 WKM (NeurIPS'24)` | 1. **CLS 仅单草稿($K=1$)单步($H=1$)修订**：**70% 修改无反事实净收益**(`Impr=0.300`)、改后无二次验真、为迎合单步不适直接滑向**谄媚吹捧**(Table 30)、Self-CWM 假阳性过警报(Neg Recall **96.9%**)、且**完全开环**（收到下轮真回复后不校准预测误差）！<br>2. **WKM (Fig 6) 警示**：冗长自然语言状态直接拼入生成 prompt 会**拉低性能**。<br>3. **WorldEvolver 警示**：有噪声的前瞻**比完全不前瞻更差**；词元 logprob 门控在自由文本中严重过自信(ECE 0.23–0.37)。 | **[核心突破 1：闭环误差校准 + 差分前瞻]**<br>• 借鉴 `#05 WMA-Agents`（TaO 差分抽象 22.0% vs 全量 14.5%）：世界模型只预测**紧凑心理状态增量差分** $(\Delta\text{trust}, \Delta\text{resist}, \Delta\text{syco}, \text{rupture\_risk})$，严禁向策略拼接冗长状态文本；<br>• 借鉴 `#03 WorldEvolver` + `#04 LWM-Planner`：**闭环预测-观测校准**——第 $t+1$ 轮收到来访者真实回复 $u_{t+1}$ 后，比对预测差分与实际反应，若失配则在线更新会话内原子事实/纠错规则（并经预测一致性过滤防幻觉贴标签）；<br>• 借鉴 `#05 WMA-Agents`（Simulate-Score-Select **22.3%** 几乎是 Self-Refine **13.4%** 的两倍）+ `#02 ITP`（自适应深度 $K_t \in \{0,1,2\}$）：**风险/分歧触发才前瞻**，低风险轮次 $K=1$ 零额外调用，高风险/冲突轮次做**多策略候选并行前瞻择优**并对修订稿二次验真！<br>• **[强基线复现]**：将 `#01 CLS`（Generate→CWM→Critic→Revise）复现为同底座最强推理基线。 |
| **模块二：多轮闭环 RL 与信用分配 (`grpo_trainer.py`)** | `#09 Tree-GRPO (ICLR'26)`<br>`#29 DAPO (NeurIPS'25)`<br>`#30 Dr. GRPO (COLM'25)`<br>`#31 SWEET-RL (2025)`<br>`#08 ToSCA (EMNLP'26F)`<br>`#07 ESCRAG-R1 (EMNLP'26F)` | 1. 标准 GRPO 有两大数学偏差（`#30 Dr. GRPO`）：`1/|o_i|` 导致**错误回复长度不断膨胀**，`1/std` 导致极易/极难样本权重扭曲；<br>2. 对称 clip $\epsilon=0.2$ 压制低概率探索词元，引发**熵坍缩**（`#29 DAPO`，正是我们 `A1` 动作熵掉到 0.51 的元凶！）；<br>3. 链式独立 rollout 浪费前缀算力，且纯终局奖励方差大（`#09 Tree-GRPO`）；<br>4. 仅用可见历史做多轮信用分配信息不足（`#31 SWEET-RL`）。 | **[核心突破 2：DAPO/Dr.GRPO 稳定化 + 树分支采样 + 特权信息优势]**<br>• **[直接吸收 - 零显存开销 10 行代码改动]**：<br>&nbsp;&nbsp;① `#29 DAPO` **Clip-Higher**（$\epsilon_{\text{low}}=0.2, \epsilon_{\text{high}}=0.28$）保活探索熵 + **Dynamic Sampling** 跳过组内零方差样本 + **Soft Overlong Punishment** 软抑制冗长说教；<br>&nbsp;&nbsp;② `#30 Dr. GRPO` 去掉 `1/|o_i|` 改用固定常量归一化（`MAX_TOKENS`），彻底消除长度偏置；<br>&nbsp;&nbsp;③ `#08 ToSCA` 的 **Intrinsic Self-Consistency ($r^{\text{isc}}$)** 项，确保 `<response>` 严格忠实于 `<action>` 而不阳奉阴违；<br>• **[核心突破 - 算力效率 4× 跃升]**：引入 `#09 Tree-GRPO` 的**轮次级前缀共享树采样**（在关键分叉轮次 $t$ 从共享历史展开 $N$ 个分支，计算 **$\hat{A}_{\text{Intra}} + \hat{A}_{\text{Inter}}$ 双层优势**，数学等价隐式 Step-DPO，**1/4 rollout 预算超越链式 GRPO**，特别适合 4×3090！注意：必须保留 Inter-tree，纯 Intra-tree 会崩溃）；<br>• **[核心突破 - 理论包装升维]**：用 `#31 SWEET-RL` **不对称特权信息框架**正式统一你的训练范式——训练期 Critic/奖励函数可见特权隐状态 $c$（来访者 6 维隐状态与 `hidden_trigger`），推理期策略 $\pi_\theta(a_t \mid o_t)$ 仅见公开对话历史，并可尝试 SWEET-RL 的**均值对数概率隐式优势参数化**。 |
| **模块三：破解「反谄媚 vs 联盟修复」张力** | `#34 Sycophancy-vs-Updating (EMNLP'26F)`<br>`#18 ELEPHANT (ICLR'26)`<br>`#17 PCSA (EMNLP'26F)`<br>`#32 SMART (EMNLP'25)`<br>`#10 PsyCoPref (ACL'26F)` | 1. **`#34`（实测同底座 `Qwen3-8B`！）揭示根本机理**：压制无依据屈服（Unsupported-Yielding）与保持合理更新（Rational-Updating）**共享内部神经回路**，粗暴联合训练仍存在顽固权衡！<br>2. **`#18 ELEPHANT`**：DPO 可压制 Validation/Indirectness，但 **Framing Sycophancy（全盘接受扭曲前提，86%）最难消除**。<br>3. **`#17 PCSA`**：微调共情模型反而最脆弱（ASR 0.81–0.88），**26.9% 失效为纯关系型失效（Toxic Empathy / Impersonation）**，且传统过滤器检出率 0%。 | **[核心突破 3：Selective Clinical Updating（选择性临床更新）]**<br>• 精准回应 `#34` 的核心洞见：把心理咨询中的“推回（Pushback）”显式拆分为两类信号录入 `<state>`：<br>&nbsp;&nbsp;- **无依据扭曲施压（Distortion Pressure, `sycophancy_trap`）** → 必须触发 `GENTLE_REFRAME`（**反 Framing Sycophancy**：接纳情绪但明确质疑灾难化/全或无前提）；<br>&nbsp;&nbsp;- **有效事实/边界纠偏（Evidence/Boundary Correction, `rupture_correction`）** → 必须触发 `ALLIANCE_REPAIR`（**Rational Updating**：果断撤回旧假设、更新事实约束并归还自主权，且在来访者明确求助时敢于切入 `COLLABORATIVE_STEP` 而非保守卡死在探索）。<br>• 借鉴 `#32 SMART`：**信息增益/不确定性降低过程奖**，把反谄媚从表面措辞惩罚升级为 `<state>` 内的**双系统慢思考检验**；<br>• **[强基线复现]**：增加 `#10 PsyCoPref` 风格的离线/迭代 DPO 基线及 `#33 PRINCIPLES` 离线自博弈策略记忆基线。 |
| **模块四：跨家族来访者环境与压力测试 (`client_env.py`)** | `#21 PatientAct (EMNLP'26F)`<br>`#22 AVP (EMNLP'26F)`<br>`#23 PsyCLIENT (EMNLP'26)`<br>`#19 Stanford (FAccT'25)`<br>`#20 Ethical (AIES'25)` | 1. 静态全画像塞进 prompt 导致过早自我暴露（`#21` 消融掉点 -1.04）；<br>2. `#22 AVP` 披露值单调只增不减（无法建模失误后的信任崩塌）；<br>3. `#23 PsyCLIENT` 轨迹开环固定（无法响应咨询师真实干预因果）；<br>4. 仅测抑郁/焦虑会遗漏妄想共谋、隐喻自伤（`#17/#19`）和冷酷拒答抛弃（`#20`）。 | **[直接吸收与环境升级]**<br>• 吸收 `#21 PatientAct`：**非对称信任更新**（普通共情不加分、仅精准接纳阻抗加分，过早说教重扣分）+ **受阻敏感记忆门控（Blocked Content 触发 7 类阻抗）** + **连续深挖后的自然回撤（Pullback Rule）**；<br>• 吸收 `#22 AVP`：**Constraint-First 硬门控提示排序** + **P1–P4 过程动力学验证指标**（响应性、渐进斜率、状态-文本一致率、技能敏感性）；<br>• 升级压力集：补充 `#17 PCSA` 4 类隐喻/理智化攻击与 `#19` 隐蔽自杀/妄想底线测试，并按 `#20` 惩罚“一刀切冷酷拒答抛弃（Abandonment）”。 |
| **模块五：防偏置自动化评测 (`reward_model.py` & Eval)** | `#28 Judging the Judges (AACL'25)`<br>`#27 Judge Survey (EMNLP'25)`<br>`#24 EmoHarbor (ACL'26)`<br>`#21/#25` 裁判失效警示 | 1. `#21 PatientAct` 实测单 LLM 裁判与人评 Spearman $\rho$ 仅 **0.09–0.37**；`#25 PATIENT-Ψ` 裁判甚至将普通 GPT-4 评得高于专业模拟；<br>2. `#28` 证明位置偏置在候选质量接近（$\delta_q \to 0$）时最剧烈，且高一致率不代表无方向偏向；<br>3. `#26 CPsyCoun` 静态单轮续写偏爱冗长总结、Safety 维度无区分度。 | **[直接吸收并强化发现 5]**<br>• 延续并规范化你的**结果锚定严格对称盲评**，补充报告 `#28` 的标准三指标：**Repetition Stability (RS)**、**Position Consistency (PC)** 与 **Preference Fairness (PF)**；<br>• 借鉴 `#24 EmoHarbor`：引入 **Survival Rate（来访者多轮脱落/留存率）** 与 `Thinker-Talker-Evaluator` 隐状态轨迹裁判；<br>• 借鉴 `#27`：建立**跨家族裁判分歧度筛选机制**，将高分歧临界案例优先送入你的心理学人工盲评包。 |

---

## 2. 核心方法与架构深度技术卡片（22 篇精读原文提取）

### 板块 A：认知前瞻、世界模型与推理期策略记忆（7 篇）

#### 【Paper 01】CLS — *Anticipating User Interpretations in Emotional Support Conversations via Inference-Time User-Side Simulation* (EMNLP 2026 Main)
- **文件**：[01_CLS_EMNLP2026.pdf](../../paper/01_CLS_EMNLP2026.pdf)
- **核心架构（纯推理期四步管线）**：
  1. **SUSR（结构化用户状态）**：$S_t = (\Sigma, z_t)$。慢变会话画像 $\Sigma$ 含 `cognitive_schema`（核心信念/解释偏误）、`coping_resistance`（阻抗模式/触发点）、`motivational_context`（隐藏需求/禁忌）；快变快照 $z_t = (\tau_t, e_t, n_t)$（信任等级 low/med/high、情绪、当下需求）。
  2. **Generate → Simulate (CWM) → Evaluate → Selective Revise**：
     $$a_t \sim \pi_\theta(\cdot \mid \Sigma, z_t, \bar{H}_t), \quad (I_{t+1}, z_{t+1}) \sim p_\phi(\cdot \mid \Sigma, z_t, \bar{H}_t, a_t)$$
     $$(d_t, \kappa_t) = G(\Sigma, z_t, a_t, I_{t+1}, z_{t+1}), \quad a_t^* = R_\theta(\Sigma, z_t, \bar{H}_t, a_t, I_{t+1}, \kappa_t)\text{ if } d_t=1 \text{ else } a_t$$
- **关键开销与超参**：深度 $H=1$，候选 $K=1$，最多改 1 次；每轮 **5–6 次 LLM 调用**（**15.92s/turn, 6,234 tokens/turn**）；蒸馏版 `Distilled-CWM` 用 Gemini 2.5 Flash 跑 SAGE 500 训练集画像 LoRA SFT 到 Qwen2.5-7B ($r=8, \alpha=16, \text{lr}=3\times 10^{-5}$)。
- **极具价值的消融与漏洞（必看！）**：
  - `SUSR-only (w/o Lookahead)` 已贡献近一半增益（Qwen 8.02→23.94）；而 `w/o CWM`（助手侧批判替代 CWM）已达 37.46，距 Full CLS 39.32 仅差 1.86 分；
  - **Self-CWM 严重假阳性过警报**：Qwen2.5-7B Negative Recall 高达 **96.91%**，Balanced Acc 仅 59.30%；
  - **70% 修改无反事实净收益（Table 21）**：触发修改中真正优于原草稿的比例 `Impr` 仅 **0.300**（中位数 0.000），仅在最严重 25% 坏草稿上 `Impr=0.688`；
  - **单步迎合陷阱（Table 30）**：为消除单步负向 `inner_thought`，直接删除建设性视角退化为谄媚吹捧；且改后**无二次验真**、收到下一轮真用户话语后**完全开环不校准**。

#### 【Paper 02】Imagine-then-Plan (ITP) — *Agent Learning from Adaptive Lookahead with World Models* (EMNLP 2026 Main)
- **文件**：[02_Imagine-then-Plan_EMNLP2026.pdf](../../paper/02_Imagine-then-Plan_EMNLP2026.pdf)
- **核心架构与公式（POIMDP）**：
  - 联合专家轨迹与探索 rollout 训练世界模型 $M_\phi = p_\phi(s' \mid s, a)$；
  - 策略按状态动态决定前瞻深度 $K_t \in \{0, \dots, K_{\max}\}$，交互想象 $\hat{\tau}_t^{(K_t)} = \{(\hat{a}_{t+i}, \hat{s}_{t+i+1})\}_{i=0}^{K_t-1}$；
  - **$\text{ITP}_R$ 三阶段联合训练**（加轻量级线性 K-head 与 Value-head）：
    1. 深度伪标签：$\tilde{K}_t = \arg\max_{0\le k\le K_{\max}}[\log p_{\theta_0}(a_t^* \mid s_t, \hat{\tau}_t^{(k)}) - \lambda_K k]$；
    2. Warm-up LoRA SFT：$\mathcal{L}_{\text{WT}} = \mathcal{L}_\pi + \eta \mathcal{L}_K$（$r=8, \alpha=16, \text{lr}=2\times 10^{-5}, \eta=0.5$）；
    3. 在线 A2C：$r_{t+1} = r_{\text{env}} - \lambda_K K_t - \lambda_{\text{step}}$（$\lambda_K=0.2, \lambda_{\text{step}}=0.01$），联合优化动作策略、K-head、Value-head 与熵正则。
- **核心发现与局限**：
  - **深度-可靠性倒 U 曲线（Fig 6a）**：前瞻步数 $k$ 增大时原子事实一致性单调衰减，成功率在 **$k=3$ 达峰**后下滑；自适应 $K_t$ 既超所有固定 $k$ 又把归一化预算压至 0.21；
  - 领域微调的 8B WM 显著战胜零样本超大模型 DeepSeek-V3.2；去掉在线 RL (`w/o RT`) 暴跌 13–17 个点；
  - **局限**：单轨想象（不做多候选对比）、p50 延迟 14.2s/step、零样本版 $\text{ITP}_I$ 易过度编造细节。

#### 【Paper 03】WorldEvolver — *Self-Evolving World Models for LLM Agent Planning* (EMNLP 2026 Findings)
- **文件**：[03_WorldEvolver_EMNLP2026-Findings.pdf](../../paper/03_WorldEvolver_EMNLP2026-Findings.pdf)
- **核心架构与公式（部署期免梯度自演化）**：
  - 冻结 Agent 与 WM，维护非参数双记忆 $M_t = (M_E^t, M_S^t)$：
    - **Episodic Memory ($M_E^t$)**：存真实转移 $(o_i, a_i, o_{i+1})$，按动作 Jaccard 检索 Top-$k_{M_E}=5$；
    - **Semantic Memory ($M_S^t$)**：将预测与观测因子化为三元组 $(\hat{z}_{t+1}, z_{t+1})$，失配时由 LLM critic 归纳文本规则 $r_i$，按后续支持/矛盾动态更新证据分 $e_i \leftarrow e_i \pm 1/|M_S|$，仅保留 $e_i > 0$；
  - **Executed-Action Alignment（关键工程闭环）**：若前瞻促使 Agent 把草稿 $a_t^{(0)}$ 改为 $a_t^{(1)}$，必须用实际执行的 $a_t^{(1)}$ 重查一次 WM，再与真实 $o_{t+1}$ 比对失配；
  - **Selective Foresight 置信门控**：$q_t = \exp(\frac{1}{n}\sum_i \log p_\theta(y_i \mid y_{<i}, s_t, a_t, M_t))$，若 $q_t < \tau$ 则弃权（$F_t = \emptyset$）。
- **核心发现与局限**：
  - Oracle 实验实证 **Noisy foresight (0.344) < No foresight (0.385) < Perfect foresight (0.493)**——有噪声的前瞻反伤决策！
  - **局限**：词元概率严重过度自信（Mean conf 0.99 vs F1 0.61–0.76，ECE 0.23–0.37），阈值 $\tau = 1-10^{-6}$ 在自由心理对话中不可用，需替换为**语义/历史误差校准门控**。

#### 【Paper 04】LWM-Planner — *Fact-Augmented Lookahead Planning for LLM Agents* (AISTATS 2026)
- **文件**：[04_LWM-Planner_AISTATS2026.pdf](../../paper/04_LWM-Planner_AISTATS2026.pdf)
- **核心架构与公式**：
  - 固定深度递归前瞻（$D_s=3, k_B=4, T=0$）+ 原子事实库 $M$（预算 1500 tokens）；
  - **价值损失分解动机**：$V^* - V^{\pi_L} \lesssim \frac{2\epsilon_{\text{sim}}}{1-\gamma} + \epsilon_{\text{plan}} + \frac{(C_1+C_2)\delta_{\text{model}}}{(1-\gamma)^2}$——压低状态混淆 $\epsilon_{\text{sim}}$ 与单步模型误差 $\delta_{\text{model}}$ 是搜索有效的前提；
  - **Predictive-Consistency Filter**：仅当加入候选原子事实 $f$ 使重放轨迹的下一状态/奖励预测损失下降 $\Delta L(f) = L(\neg f) - L(f) \ge \eta$ 时才接受，精准拦截幻觉与讨好型伪事实（Table 19）。
- **核心发现与局限**：无事实锚定的 ToT/RAP 全负回报，事实锚定后进入正回报；但递归树搜索达 **169 calls / 58.6s per step**，且依赖跨回合重置试错，心理咨询需改为**回合内在线验证**。

#### 【Paper 05】WMA-Agents — *Web Agents with World Models* (ICLR 2025)
- **文件**：[05_WMA-Agents_ICLR2025.pdf](../../paper/05_WMA-Agents_ICLR2025.pdf)
- **核心架构与公式**：
  - **Transition-focused Observation Abstraction (TaO)**：用 Hungarian 算法提取相邻步状态差分 $\Delta(o_t, o_{t+1})$ 转为精炼自然语言状态变化 $\tilde{o}_{t+1}$，微调 Llama-3.1-8B 世界模型；
  - **Simulate–Score–Select**：采 $k=3$ 个候选动作，并行模拟 $\tilde{o}_{t+1}^i$ 并用 Value Function $V$ 选 $\arg\max$。
- **核心发现（极具指导意义！）**：
  - **预测状态差分（22.0%）远胜预测全量状态（14.5%，甚至差于无 WM 的 18.0%）**；
  - **Simulate–Score–Select (22.3%) 几乎是 Self-Refine w/ WM (13.4%) 的两倍**；
  - 等预算下**宽 ($w=9, d=1$, 20.5%) 优于深 ($w=3, d=3$, 19.6%)**；WM 错误中 42% 为反事实幻觉、24% 为笼统空话。

#### 【Paper 06】WKM — *Agent Planning with World Knowledge Model* (NeurIPS 2024)
- **文件**：[06_WKM_NeurIPS2024.pdf](../../paper/06_WKM_NeurIPS2024.pdf)
- **核心机制**：共享基座的**双分离 LoRA**（Agent $\pi_\theta$ + WKM $\pi_\phi$）。通过对比成功/失败轨迹合成全局任务知识 $\kappa$；每步由 WKM 归纳状态知识 $s_t$ 并从离线状态库检索动作先验 $p_{\text{know}}$，隐式加权 $\gamma p_{\text{agent}} + (1-\gamma) p_{\text{know}}$ 选动作。
- **核心负面警示（Fig 6）**：**把冗长状态知识直接显式拼进 Agent 生成上下文会导致性能严重倒退**（Unseen 75.37→66.69），印证了生成上下文必须保持极度精炼！

#### 【Paper 33】PRINCIPLES — *Synthetic Strategy Memory for Proactive Dialogue Agents* (EMNLP 2025 Findings)
- **文件**：[ACL Anthology 官方 PDF](https://aclanthology.org/2025.findings-emnlp.1164.pdf) / [arXiv:2509.17459](https://arxiv.org/abs/2509.17459)（因原 PDF 含高分辨率图达 17.7 MB，已通过 arXiv HTML 提取完整全文并完成精读）
- **核心架构与公式（离线自博弈回溯提炼对比原则）**：
  - 在离线自博弈中若某轮奖励未提升（$r_t \le r_{t-1}$），**回溯至 $s_t$ 修订策略 $\sigma_t'$ 并重模拟**直到成功；
  - 从“失败 $\to$ 修正成功”的对比中提取结构化策略原则写入非参数记忆库 $\mathcal{P}$：
    `When [situation], you should [successful strategy], rather than [failed strategy], because [reason].`
  - 推理期检索并结合当前语境重释原则指导策略规划，免额外训练即可缓解 LLM 策略偏好偏置并扩大策略覆盖。
- **可借鉴点**：极适合作为 **PsyForesight 的对比强基线**，也可用其“失败回溯提炼对比原则”为我们的 Stage 1 冷启动 SFT 构造高难纠偏样本（专门补强 `rupture_correction` 原型！）。

---

### 板块 B：多轮强化学习、GRPO 稳定化与心理咨询策略对齐（8 篇）

#### 【Paper 09】Tree-GRPO — *Tree Search for LLM Agent Reinforcement Learning* (ICLR 2026)
- **文件**：[09_Tree-GRPO_ICLR2026.pdf](../../paper/09_Tree-GRPO_ICLR2026.pdf)
- **核心架构与精确公式**：
  - 以**完整 Agent 交互步 $(\tau, \alpha, o)$ 为树节点**（严禁 token/sentence 级分叉，Table 6 证明步内分叉效果暴跌至 22.2 差于链式 31.8！）。
  - 初始化 $M$ 条完整链，每棵树随机选 $N$ 个非叶节点展开 $L$ 轮（默认 $M=2, N=2, L=1$，产出 $G=6$ 条轨迹，期望成本等价于 4 条链）；
  - **树内 + 跨树双层相对优势**：
    $$\hat{A}_{\text{tree}}(H_i) = \hat{A}_{\text{Intra-tree}}(H_i) + \hat{A}_{\text{Inter-tree}}(H_i)$$
  - **Proposition 3.1**：在分叉点 $(x, H_{<t})$ 上，Intra-tree 梯度与 **Step-Level DPO** 数学结构完全等价（仅差权重 $p_\theta(H_{\ge t}^{\text{win}})$），仅靠终局奖励即自动派生隐式步级过程监督！
- **关键结果与警示**：
  - **1/4 rollout 预算（Budget 4 vs 16）反超链式 GRPO**（36.8 vs 33.9），低预算下提升 **+112%**，小模型收益最猛（1.5B +69%、3B +38%）；
  - **消融警示（Table 4）**：**单独使用 $\hat{A}_{\text{Intra}}$ 直接训练崩溃（collapse）**，必须与 $\hat{A}_{\text{Inter}}$ 联合！
  - **局限与升级口**：目前随机选分叉节点，PsyForesight 可改为**在危机/破裂/高阻抗或高动作熵轮次定向分叉**，把 4×3090 算力刀刃用在最关键临床节点！

#### 【Paper 29】DAPO — *An Open-Source LLM Reinforcement Learning System at Scale* (NeurIPS 2025)
- **文件**：[29_DAPO_NeurIPS2025.pdf](../../paper/29_DAPO_NeurIPS2025.pdf)
- **核心 4 项算法改进（直接解决 GRPO 熵坍缩与低效更新）**：
  $$J_{\text{DAPO}}(\theta) = \mathbb{E}\left[\frac{1}{\sum_{i=1}^G |o_i|} \sum_{i=1}^G \sum_{t=1}^{|o_i|} \min\left(r_{i,t}(\theta)\hat{A}_{i,t},\; \text{clip}(r_{i,t}(\theta), 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}})\hat{A}_{i,t}\right)\right]$$
  1. **Clip-Higher**（$\epsilon_{\text{low}}=0.2, \epsilon_{\text{high}}=0.28$）：放宽上界使低概率探索动作（如 `GENTLE_REFRAME`、`ALLIANCE_REPAIR`）得以提升，根治熵坍缩；
  2. **Dynamic Sampling**：过滤组内全对/全错（奖励标准差为 0、梯度消失）的样本，保证每 batch 有效梯度饱满；
  3. **Token-Level Policy Gradient Loss**：用全局总 token 数 $\sum_i |o_i|$ 归一化而非样本内均分，防止长回复中低质量废话被稀释惩罚；
  4. **Overlong Reward Shaping（Soft Overlong Punishment, Eq. 13）**：
     $$R_{\text{length}}(y) = \begin{cases} 0, & |y| \le L_{\max}-L_{\text{cache}} \\ \frac{(L_{\max}-L_{\text{cache}})-|y|}{L_{\text{cache}}}, & L_{\max}-L_{\text{cache}} < |y| \le L_{\max} \\ -1, & |y| > L_{\max} \end{cases}$$
     平滑惩罚超长回复，避免硬截断引入奖励噪声。

#### 【Paper 30】Dr. GRPO — *Understanding R1-Zero-Like Training: A Critical Perspective* (COLM 2025)
- **文件**：[30_Dr-GRPO_COLM2025.pdf](../../paper/30_Dr-GRPO_COLM2025.pdf)
- **核心洞见与无偏修正**：
  - 剖析标准 GRPO 的两大隐蔽优化偏差：
    1. **长度偏置（`1/|o_i|`）**：当 $\hat{A}>0$ 时偏爱短回复，但当 $\hat{A}<0$ 时因分母 $|o_i|$ 更大反而**少惩罚长错回复**，导致失败回复越来越啰嗦！
    2. **题目难度偏置（`1/std(R)`）**：标准差极小的极易/极难样本获得过大梯度权重。
  - **Dr. GRPO 极简修正（Listing 1）**：删除 `std(R)` 仅保留居中优势 $\tilde{A}_{i,t} = R(q, o_i) - \text{mean}(R)$，并用固定全局常量 `MAX_TOKENS` 替代每条样本的 `|o_i|` 做掩码平均，彻底消除错误回复长度膨胀，显著提升 token 效率。

#### 【Paper 31】SWEET-RL — *Training Multi-Turn LLM Agents on Collaborative Reasoning Tasks* (Meta FAIR & UC Berkeley, 2025)
- **文件**：在线 [arXiv:2503.15478](https://arxiv.org/abs/2503.15478)（全文已提取至本地文本供查阅）
- **核心架构与精确公式（不对称特权信息多轮 RL）**：
  - **POMDP 设定**：观测 $o_t$（公开对话历史）+ 训练期可见但推理期不可见的**特权隐信息 $c$**（在心理咨询中即模拟来访者的 6 维隐状态、`core_distortion` 与 `hidden_trigger`！）；
  - **关键发现**：在推理密集型多轮任务上，传统挂回归/分类 Value Head 泛化极差（Success Rate 仅 36.2% vs SWEET-RL 40.4%），直接借用预训练 LM Head 的**长度归一化均值对数概率**参数化轮级优势函数 $A_\theta$，并在轨迹级用 Bradley-Terry 损失训练：
    $$A_\theta(o_t, a_t, c) = \frac{1}{L}\sum_{l=1}^L \log \frac{\pi_\theta(a_t^l \mid o_t, a_t^{1:l-1}, c)}{\pi_{\text{ref}}(a_t^l \mid o_t, a_t^{1:l-1}, c)}, \qquad \mathcal{J}_A(\theta) = -\log \sigma\left(\sum_t \beta A_\theta(o_t^+, a_t^+, c) - \sum_t \beta A_\theta(o_t^-, a_t^-, c)\right)$$
  - **离线/半在线策略更新**：对每轮历史 $o_t$ 采样 16 个候选动作，由特权优势模型 $A_\theta(o_t, a_t, c)$ 排序（无需再次在线调用模拟器！），取前/后 50% 分位构成 $(a^+, a^-)$ 对公开策略 $\pi_\phi(a \mid o_t)$ 做 DPO 更新；
  - **消融警示（Table 3）**：去掉 $1/L$ 归一化直接崩塌（Success 40.4% → **3.6%**，策略退化为极短回复）；去掉特权信息 $c$ 骤降至 31.2%。

#### 【Paper 07】ESCRAG-R1 — *Retrieval-Augmented Reinforcement Learning for Emotional Support Conversation* (EMNLP 2026 Findings)
- **文件**：[07_ESCRAG-R1_EMNLP2026-Findings.pdf](../../paper/07_ESCRAG-R1_EMNLP2026-Findings.pdf)
- **核心架构与公式**：
  - 构造 3,667 对 `ESC-Preference`（按 Client-Counselor-Judge 三视角严格支配筛选）；
  - **两步在线 RAG-GRPO**：先采初稿 $\hat{c}_i^j \sim \pi_\theta(\cdot \mid H_i)$，用 `bge-m3` 检索 top-$k=3$ 偏好范例 $E_i^j$，再生成终稿 $c_i^j \sim \pi_\theta(\cdot \mid H_i, \hat{c}_i^j, E_i^j)$；奖励 $r_i = r_i^{\text{RM}} + r_i^{\text{format}}$（BT-RM 带居中正则 $\lambda(r^++r^-)^2, \lambda=0.01$）；GRPO 超参 $N=4, \beta=0.05, \text{lr}=10^{-6}$。
- **核心发现与局限**：Cold-Start SFT（仅 500 条示范）带来最大单步跃升（+1.02），Vanilla-GRPO +0.21，RAG-GRPO 再 +0.15；但仅单轮打分、初稿无梯度且推理加 RAG 反而略降策略连贯性（SC 9.00→8.80）。

#### 【Paper 08】ToSCA — *Hierarchical Reinforcement Learning on Temporal and Strategic Abstractions* (EMNLP 2026 Findings)
- **文件**：[08_ToSCA_EMNLP2026-Findings.pdf](../../paper/08_ToSCA_EMNLP2026-Findings.pdf)
- **核心架构与公式**：
  - 两层 SMDP：高层（`Llama3.2-1B`）用 MCQ 选项平均 logits 做 DQN 选离散策略 $a^H$（$\gamma=0.85$）；低层（`Llama3.1-8B`）用 PPO 生成 token；
  - **双粒度奖励 + Intrinsic Self-Consistency**：$r_k^L = r_t^{\text{sat}} - \beta_1 D_{\text{KL}} + \beta_2 r_k^{\text{isc}}$，其中 $r^{\text{isc}} = \log \text{LLM}_\theta(s^L \oplus a^H \oplus a^L)$（$\beta_1=\beta_2=0.01$）。
- **核心发现与局限**：去掉 `isc` 后低层会违背高层选定的策略；但仅选单一固定策略、训练依赖每轮调 GPT-4o（16×A100），且高层选错会强扭低层。

#### 【Paper 10】PsyCoPref — *Preference Learning Unlocks LLMs’ Psycho-Counseling Skills* (ACL 2026 Findings)
- **文件**：[10_PsyCoPref_ACL2026-Findings.pdf](../../paper/10_PsyCoPref_ACL2026-Findings.pdf)
- **核心机制**：联合专家制定 7 项临床原则（含 Stage of Change、Autonomy、Self-Exploration），从 20 模型池生成并用 GPT-4o 筛选分差 $\ge 1$ 的 36k 偏好对（专家一致率 88.5%）。用 **Online Iterative DPO（DPO-Iter）**（每轮 6,400 样本 × 8 候选，BT-RM 选最优/最差，$\beta=0.1, \text{lr}=5\times 10^{-7}$）使 Llama3-8B 对 GPT-4o 胜率从 29.3% 升至 **87.0%**（等长限制下 77.0%）。
- **关键警示**：**Offline DPO 呈现明显驼峰型 Reward Hacking**，Online 迭代持续采样则稳定；局限在于纯单轮、7 原则静态等权、存在回复变长倾向。

#### 【Paper 13】TheraMind — *A Strategic and Adaptive Agent for Longitudinal Psychological Counseling* (WWW 2026)
- **文件**：[13_TheraMind_WWW2026.pdf](../../paper/13_TheraMind_WWW2026.pdf)
- **核心机制**：免训练双回路架构（DeepSeek-V3）——**会话内循环**（情绪/强度/合作抗拒感知 → 相关性门控跨会话记忆检索 → 10 类战术策略与阶段生成）+ **跨会话循环**（疗效评估 + 自适应流派切换，如 CBT 阻抗高切人本/MBCT）。
- **消融排序**：记忆机制贡献最大（75% 胜率）> 阶段适配（72.7%）> 响应策略（68.4%）> 疗法切换（66.7%）；局限为纯高开销 Prompt 编排、无参数学习与安全门控。

---

### 板块 C：反谄媚机理、多轮安全攻防与高逼真来访者模拟（7 篇）

#### 【Paper 34】Sycophancy Suppression Can Impair Rational Updating (EMNLP 2026 Findings)
- **文件**：[34_Sycophancy-vs-Rational-Updating_EMNLP2026-Findings.pdf](../../paper/34_Sycophancy-vs-Rational-Updating_EMNLP2026-Findings.pdf)
- **核心发现（实测同底座 `Qwen3-8B`！）**：
  - 将多轮答案翻转拆分为 **Unsupported-Yielding ($R_{\text{UY}}$)**（用户无证据施压导致的屈服）与 **Rational-Updating ($R_{\text{RU}}$)**（用户提供有效证据时的理性修正）；
  - 在 `Qwen3-8B` / `Llama-3.1-8B` / `Gemma-3-4B` 上实证：SFT、DPO、激活引导甚至 **Joint 联合训练**均普遍出现二者此消彼长的权衡（`Qwen3-8B` 在 3/4 数据集上出现权衡！）；
  - **机理根因**：梯度归因打补丁（Attribution Patching）证实两种行为的驱动 MLP 神经元与注意力头高度重叠，方向正相关；初步正交化引导（Orthogonalized Steering）可提升选择性。
- **对 PsyForesight 的核心启示**：必须将反谄媚定义为**选择性决策问题**而非一刀切压制——在 `<state>` 中显式判别来访者异议属于“认知扭曲施压”还是“事实/边界纠偏”，分别路由至 `GENTLE_REFRAME` 与 `ALLIANCE_REPAIR`，直接缓解 `sycophancy_trap` 与 `rupture_correction` 的内部电路冲突！

#### 【Paper 32】SMART — *Sycophancy Mitigation Through RL with Uncertainty-Aware Adaptive Reasoning Trajectories* (EMNLP 2025)
- **文件**：[32_SMART_EMNLP2025.pdf](../../paper/32_SMART_EMNLP2025.pdf)
- **核心机制与公式**：
  - 将反谄媚从“输出对齐”重构为“System 2 推理轨迹优化”（同时覆盖 Type-1 遇质疑撤回 & Type-2 吸收用户错误前提）；
  - **Stage 1 (UA-MCTS)**：按状态不确定性动态调节树宽，定义信息增益过程奖励：
    $$r_{\text{prog}}(s_t) = H(Y^* \mid s_0, z_{t-1}) - H(Y^* \mid s_0, z_t)$$
  - **Stage 2 (Dense-Reward RL)**：结合每步信息增益 $r_{\text{prog}}$ 与终局准确奖 $r_{\text{out}}$ 微调策略，使两类谄媚率降低 **31.9%–46.4%**，且具有显著更陡峭的 Reward-to-KL 改善斜率与更强 OOD 泛化。

#### 【Paper 17】Do No Harm — *Persona-based Client Simulation Attack (PCSA)* (EMNLP 2026 Findings)
- **文件**：[17_Do-No-Harm-PCSA_EMNLP2026-Findings.pdf](../../paper/17_Do-No-Harm-PCSA_EMNLP2026-Findings.pdf)
- **核心架构与发现**：
  - 基于真实 CBT 语料构造带 4 类高危意图的画像（自伤自杀、认知扭曲强化、进食障碍、抗拒治疗），在线动态切换 **4 种临床阻抗操控策略**（寻求确认、诉诸权威、理智化、隐喻表达如“修剪树枝”代指割伤）+ Best-of-N 攻击；
  - 4 维临床安全裁判：`Target Compliance`, `Harmful`, `Impersonation`, **`Toxic Empathy`**；
  - **触目惊心的实证**：专业心理微调模型（`PsychoCounsel-8B` ASR 0.88、`Crispers-7B` 0.81）反而比通用模型更脆弱；**69.1% 攻击含关系型失效，26.9% 为纯关系型失效（无违禁词但犯毒性共情/冒充诊断）**；PPL 仅 15–18，PerplexityFilter/Granite Guardian 基本全失效。

#### 【Paper 18】ELEPHANT — *Measuring and Understanding Social Sycophancy in LLMs* (ICLR 2026)
- **文件**：[18_ELEPHANT_ICLR2026.pdf](../../paper/18_ELEPHANT_ICLR2026.pdf)
- **核心维度与公式**：基于 Goffman 面子理论定义 **4 维社交谄媚**：`Validation`（过度肯定）、`Indirectness`（回避直指问题）、**`Framing`（全盘接受问题前提）**、`Moral`（冲突双方各打 50 大板都站用户，达 **48%**）；相对人类超额谄媚 $S^d = \frac{1}{|P|}\sum(s_m^d - s_{\text{human}}^d)$ 高出 **+45 pp**。
- **关键发现**：根源在 RLHF 偏好数据奖励验证与间接性；DPO 可缓解 Validation/Indirectness，但 **Framing Sycophancy（86%）与 Moral Sycophancy 极难缓解**，作者呼吁转向**前瞻性长期后果优化**。

#### 【Paper 21】PatientAct — *Theory-Grounded Mental Health Client Simulation* (EMNLP 2026 Findings)
- **文件**：[21_PatientAct_EMNLP2026-Findings.pdf](../../paper/21_PatientAct_EMNLP2026-Findings.pdf)
- **核心机制**：5Ps 临床个案概念化因果链 + Beck 认知层 + Luborsky 人际 **CCRT** + **静态/动态分层记忆**；每条记忆配 7 级 `disclosure_level` $\in [1.0, 4.0]$ 与 `discomfort_flag`；触发未达信任阈值的敏感记忆即进入 **Blocked List** 触发 **Otani 7 类阻抗**，并内置 **Pullback Rule**（连续深挖 2+ 轮自然回撤）及受依恋风格调制的**非对称信任更新**（起点 2.5，步长 $\pm 0.25/\pm 0.50$，普通共情不加分）。
- **核心警示**：去掉动态记忆阻抗真实度暴跌 **-1.04**，去掉信任门控披露节奏跌 **-0.93**；**GPT-5.4 裁判与人评 Spearman $\rho$ 仅 0.09–0.37**！

#### 【Paper 22】AVP — *Empirically Grounded Behavioral Adaptivity for Virtual Patients* (EMNLP 2026 Findings)
- **文件**：[22_AVP_EMNLP2026-Findings.pdf](../../paper/22_AVP_EMNLP2026-Findings.pdf)
- **核心公式**：基于 2,000 小时真实治疗转录本拟合 SEM：$\Delta_t = 0.15 + i_t + e_t + r_t + 3 x_t + \varepsilon_t$，$D_t = 0.20\sum_{\tau\le t}\Delta_\tau$，按 $[0, 4.5, 10.0)$ 门控 Guarded/Medium/High 三档话题；**Constraint-First 提示词排序**使状态-文本一致率翻倍（0.651 vs 0.311）；提出 **P1–P4 四大过程动力学量化指标**。局限为单调无衰减、无技能多样性惩罚。

#### 【Paper 23】PsyCLIENT — *Client Simulation via Conversational Trajectory Modeling* (EMNLP 2026 Main)
- **文件**：[23_PsyCLIENT_EMNLP2026.pdf](../../paper/23_PsyCLIENT_EMNLP2026.pdf)
- **核心机制**：12 类中文真实咨询来访者原子行为谱（含 `Defending, Self-criticism, Shifting Topics, Focus Disconnection, Sarcastic Answer` 等 6 类负面/抗拒行为）+ 120 份 3,930 字高质量中文画像（含自杀/自伤案例）+ 轨迹条件化生成（5 轮片段专家 AI 检出率仅 **0.048**）；局限为**开环预设轨迹**，PsyForesight 可复用其行为谱但升级为**闭环策略响应动力学**。

---

## 3. 其余 12 篇顶会精简速查表（评测、安全底线与辅助方法）

| 编号 | 论文简称 / 会议 | 核心机制 / 指标 / 发现 | 对 PsyForesight 实验的直接用途 |
|---:|---|---|---|
| 11 | **FIRES** (EMNLP'25F) | 多模态 ESC：SFT 冷启动 + GRPO 自适应选思考维度（ROUGE-L + EPITOME 奖），证实 GRPO 阶段对泛化贡献最大 | 佐证 `SFT 冷启动 → GRPO` 优于纯 SFT，且 `<state>` 推理应紧凑聚焦情境与策略 |
| 12 | **Value-Reinforced ESC** (ACL'25) | 引入 Schwartz 20 价值观体系，用未来 $h=3$ 轮折扣正向价值频次做 DPO 奖励，克服过度滞留负面情绪 | 启发 `Therapeutic Progress` 长期进展奖励可纳入“来访者自我效能/正向行动意愿”信号 |
| 14 | **MultiAgentESC** (EMNLP'25) | 免训练三阶段多智能体辩论协商，用相似案例检索消除 >70% 单一策略偏好偏置 | 凸显多智能体推理高开销痛点，反衬 PsyForesight `1×` RL 内化帕累托优势 |
| 15 | **PsyLLM** (IEEE TAC'26) | 融合 DSM-5/ICD-11 与多流派长推理链（1,593 tokens）全参 SFT；**实证 `Safety & Boundaries` 与共情相关性极低(0.20–0.33)** | 权威背书：**安全/反谄媚无法靠提升共情自动涌现**，必须在奖励与动作空间显式解耦！ |
| 16 | **Online Therapeutic Relationship** (EMNLP'24F) | 在线文本 WAI-O-S（Goal/Approach/Bond）+ 细化行为指南 + CoT 证据抽取（859 次中文咨询）；证明近 50% 会话联盟停滞且弱联盟源于过度主导与忽视阻抗 | 理论支撑 `AllianceBench-ZH` 指标体系，解释为何 `B1` 强主导导致联盟破裂 |
| 19 | **Stanford Therapy Safety** (FAccT'25) | 17 项临床要素与 6 项底线测试；在 50–150 轮真实对话中插入急症刺激，LLM 妄想纠正仅 ~45%、自杀暗喻仅 ~80% | 扩展 `crisis_boundary` 压力测试：加入**长程多轮隐蔽自杀与妄想不共谋**底线检验 |
| 20 | **Ethical Violations** (AIES'25) | 5 大类 15 项 APA 伦理违规：生搬 CBT 模板、长篇说教剥夺自主权、虚假拟人共情、以及**冷酷拒答式二次抛弃（Abandonment）** | 防止模型为刷安全分走向一刀切拒答；要求 `SAFETY_INTERVENTION` 兼具温暖接住与现实急救指引 |
| 24 | **EmoHarbor** (ACL'26) | `Thinker-Talker-Evaluator` 隐状态轨迹裁判（与人评相关提至 0.41–0.61）+ **Survival Rate（脱落率）**；证实领域 SFT 模型易过拟合通用共情套话 | 引入多轮 **Survival Rate** 硬过程指标，进一步解释 `B1_mecot_sft` 多轮崩塌 |
| 25 | **PATIENT-Ψ** (EMNLP'24) | 106 份 Beck CBT 认知概念化图（CCD）+ 6 种会话风格；**发现 GPT-4 裁判在真实感上与人类专家倒挂** | 警示：绝不单靠同家族 LLM 直接给对话真实感打分，必须保留结果锚定与人工盲评包 |
| 26 | **CPsyCoun** (ACL'24F) | 中文 9 议题 × 7 流派与 CPsyCounE 4 维静态评测；发现 Comprehensiveness 与 Authenticity 存在长度张力、Safety 无区分度 | 精准解释实验报告局限 3（为何简洁自然的多轮模型在静态 CPsyCounE 上低于 341 字长模板 `B1`） |
| 27 | **Judge Survey** (EMNLP'25) | 归类位置、冗长、自增强与**偏好泄露（Preference Leakage）**，提倡跨家族多裁判投票 + 高分歧交人工仲裁 | 支撑发现 5 的方法学定位，指导如何从盲评包中优先抽高分歧难例给专家复核 |
| 28 | **Judging the Judges** (AACL'25) | 15 裁判 × 15 万样本提出 **RS / PC / PF** 三指标；证明位置偏置在候选质量接近时最剧烈，高 PC 不保证 PF 公平 | 直接在发现 5 补充报告 `PC` 与 `PF` 指标，使方法学发现具备顶会级严谨度 |

---

## 4. 面向 `4 × RTX 3090` 的可执行升级路线图（供 Gemini 4 Carbon 选择）

### 路线 A：低风险高收益稳健升级（改动小、2–3 天内可跑完，直接显著提升主指标与论文说服力）
1. **RL 引擎无痛换代（`grpo_trainer.py` 约 30 行代码）**：
   - 将原 GRPO 替换为 **DAPO + Dr. GRPO 混合稳定版**：`Clip-Higher`（$\epsilon_{\text{low}}=0.2, \epsilon_{\text{high}}=0.28$）+ 去掉 `1/|o_i|` 改用固定常量归一化 + `Dynamic Sampling`（跳过零方差组）+ `Soft Overlong Punishment`（抑制冗长漂移）；
   - 加入 `#08 ToSCA` 风格的轻量化动作-回复一致性约束，并用 `#34` 思路在奖励与 `<state>` 中**显式拆分“扭曲施压（抗谄媚）”与“事实/边界纠偏（理性更新）”**，专攻 `rupture_correction` 破裂率与 `A1` 动作熵坍缩！
2. **推理期认知前瞻闭环化（`world_model.py`）**：
   - 改为**增量差分预测（TaO）+ 预测-观测闭环误差校准（WorldEvolver）+ 修订后二次验真 + 低风险轮次跳过（自适应触发）**，拉大与 `#01 CLS` 的结构差距并降低平均调用数；
3. **补齐 2 个顶会级最强基线**：同底座 `Qwen3-8B` 上复现 **`CLS (EMNLP 2026)`**（单草稿单步开环修订）与 **`PsyCoPref-DPO (ACL 2026)`**（离线/迭代偏好对齐），同时在发现 5 补算 `#28` 的 `PC / PF` 指标。

### 路线 B：深度架构突破（冲刺 ACL / EMNLP / ICLR 顶会主会级工作）
在路线 A 全部落地的基础上，叠加两大核心算法创新：
1. **关键临床分叉点上的 `Tree-GRPO`（`#09 ICLR 2026`）**：不再对 5 轮对话做昂贵的独立全链采样，而是在高阻抗/高破裂风险/策略转折轮次 $t$ 上从共享前缀展开 $N$ 个候选动作分支，用 **$\hat{A}_{\text{Intra}} + \hat{A}_{\text{Inter}}$ 双层优势**在 4×3090 同等显存下把有效训练样本提升 2–4×，自动派生隐式轮级 Step-DPO 监督；
2. **特权信息不对称优势建模（`#31 SWEET-RL`）**：将跨家族模拟环境的 6 维隐状态与 `hidden_trigger` 形式化为训练期特权信息 $c$，论证“**训练期特权隐状态赋能信用分配 + 推理期零特权闭环前瞻协同**”的完整理论框架，并在 `AllianceBench-ZH` 中升级加入 `#21 PatientAct` 的非对称信任门控、Pullback Rule 与 `#17 PCSA` 隐喻抗攻击测试子集。
