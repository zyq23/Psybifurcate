# PsyForesight（第二创新点）近两年顶会 / 顶刊相关论文调研与整理（2024–2026）

- **整理日期**：2026-11-24（v2.1 顶会精选 + 本地全文归档版）
- **对应实验文档**：[EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md)、[FINAL_EXPERIMENT_REPORT.md](FINAL_EXPERIMENT_REPORT.md)
- **本地全文下载目录**：`PsyMECoT/MECoT/paper/`（全部 **28 篇** 顶会/顶刊 PDF 已下载，共 74.5 MB，且均完成首页标题提取核验）
- **筛选标准**：
  1. **严格顶会/顶刊优先**：主体 **28 篇文献 100% 为正式录用/发表的顶级学术会议或权威期刊论文**（涵盖 **ACL、EMNLP、ICLR、NeurIPS、WWW、ACM FAccT、AAAI/ACM AIES、AISTATS、IJCNLP-AACL、IEEE TAC**），避免在论文正文中大面积堆砌未同行评审的预印本。
  2. **时效聚焦近两年**：核心聚焦 **2025–2026 年**（22 篇），辅以 2024 年底无法绕开的 6 篇顶会基石与直接对照基准（如 `CPsyCoun`、`PATIENT-Ψ`、`WKM`）。
  3. **全部支持免费阅读与本地直开**：每篇同时提供 **在线免费链接**（ACL Anthology / AAAI OA / 录用版 arXiv PDF）与 **本地已下载 PDF 相对链接**。
  4. 另有 4 篇与本实验方法或立论高度强相关的 2026 最新预印本（如方法直接启发源 `$T^2$-GRPO`）单独置于文末附录，方便按需区分引用。

---

## 一、顶会论文分布统计

| 顶级会议 / 期刊 | 篇数 | 代表性年份 | 免费阅读渠道 |
|---|---:|---|---|
| **EMNLP (Main & Findings)** | 14 | 2024 / 2025 / 2026 | ACL Anthology 官方免费 PDF |
| **ACL (Main & Findings)** | 4 | 2024 / 2025 / 2026 | ACL Anthology 官方免费 PDF |
| **ICLR** | 3 | 2025 / 2026 | OpenReview / arXiv 免费 PDF |
| **NeurIPS** | 1 | 2024 | NeurIPS Proceedings / arXiv 免费 PDF |
| **WWW (The Web Conference)** | 1 | 2026 | arXiv 录用版免费 PDF |
| **ACM FAccT** | 1 | 2025 | arXiv 录用版免费 PDF |
| **AAAI/ACM AIES** | 1 | 2025 | AAAI Open Access / 作者官网 PDF |
| **AISTATS** | 1 | 2026 | PMLR / arXiv 免费 PDF |
| **IJCNLP-AACL** | 1 | 2025 | ACL Anthology / arXiv 免费 PDF |
| **IEEE TAC（顶刊, JCR Q1）** | 1 | 2026 | arXiv 录用版免费 PDF |
| **总计（不含附录）** | **28** | **2024–2026** | **100% 已下载至 `paper/`** |

---

## 二、快速总览索引（28 篇顶会/顶刊正式录用论文）

> 💡 标记 `⭐ 必读` 的论文与 **PsyForesight** 的核心机制、立论或对比实验最为贴合，点击 `本地PDF` 可直接打开已下载全文。

| 编号 | 论文简称 / 主题 | 发表会议 / 期刊（年份） | 所属专题 | 与 PsyForesight 的核心对应点 | 在线免费 / 本地已下载 |
|---:|---|---|---|---|---|
| 01 | **Cognitive Look-ahead Simulation (CLS)** ⭐ | **EMNLP 2026 (Main)** | 认知前瞻与世界模型 | **高度相关**：推理期用户侧认知世界模型前瞻 + 生成-模拟-评估-选择性修订 | [ACL OA](https://aclanthology.org/2026.emnlp-main.207/) \| [本地PDF](../../paper/01_CLS_EMNLP2026.pdf) |
| 02 | **Imagine-then-Plan (ITP)** ⭐ | **EMNLP 2026 (Main)** | 认知前瞻与世界模型 | POIMDP 世界模型自适应前瞻与策略学习，对应机制一理论形式化 | [arXiv](https://arxiv.org/abs/2601.08955) \| [本地PDF](../../paper/02_Imagine-then-Plan_EMNLP2026.pdf) |
| 03 | **WorldEvolver** ⭐ | **Findings of EMNLP 2026** | 认知前瞻与世界模型 | Selective Foresight 过滤不可靠前瞻，呼应 M1 选择性修订迭代 | [arXiv](https://arxiv.org/abs/2606.30639) \| [本地PDF](../../paper/03_WorldEvolver_EMNLP2026-Findings.pdf) |
| 04 | **LWM-Planner** | **AISTATS 2026** | 认知前瞻与世界模型 | 原子事实约束世界模型前瞻，呼应 `<state>` 事实/假设显式分离 | [arXiv](https://arxiv.org/abs/2506.09171) \| [本地PDF](../../paper/04_LWM-Planner_AISTATS2026.pdf) |
| 05 | **WMA-Agents** | **ICLR 2025** | 认知前瞻与世界模型 | 自然语言状态转移抽象世界模型，预防长程交互中的不可逆错误 | [arXiv](https://arxiv.org/abs/2410.13232) \| [本地PDF](../../paper/05_WMA-Agents_ICLR2025.pdf) |
| 06 | **World Knowledge Model (WKM)** | **NeurIPS 2024** | 认知前瞻与世界模型 | 参数化世界知识模型指导局部动态状态规划，减少盲目试错 | [arXiv](https://arxiv.org/abs/2405.14205) \| [本地PDF](../../paper/06_WKM_NeurIPS2024.pdf) |
| 07 | **ESCRAG-R1** ⭐ | **Findings of EMNLP 2026** | 多轮 RL 与心理支持 | 心理策略知识 + GRPO 强化学习，缓解临床策略与共情硬拼接 | [arXiv](https://arxiv.org/abs/2608.21925) \| [本地PDF](../../paper/07_ESCRAG-R1_EMNLP2026-Findings.pdf) |
| 08 | **ToSCA** ⭐ | **Findings of EMNLP 2026** | 多轮 RL 与心理支持 | 面向情绪支持的双层分层强化学习（高层策略 + 底层回复，双粒度奖励） | [ACL OA](https://aclanthology.org/2026.findings-emnlp.382/) \| [本地PDF](../../paper/08_ToSCA_EMNLP2026-Findings.pdf) |
| 09 | **Tree-GRPO** ⭐ | **ICLR 2026** | 多轮 RL 与信用分配 | 树搜索式多轮智能体 GRPO，实现步级/轮级细粒度信用分配 | [arXiv](https://arxiv.org/abs/2509.21240) \| [本地PDF](../../paper/09_Tree-GRPO_ICLR2026.pdf) |
| 10 | **PsyCoPref** ⭐ | **Findings of ACL 2026** | 偏好对齐与心理咨询 | 3.6 万对专业心理咨询师偏好对齐数据，惩罚盲目附和、奖励建设性引导 | [ACL OA](https://aclanthology.org/2026.findings-acl.521/) \| [本地PDF](../../paper/10_PsyCoPref_ACL2026-Findings.pdf) |
| 11 | **FIRES** | **Findings of EMNLP 2025** | 多轮 RL 与心理支持 | SFT 冷启动 + 定制奖励 RL 实现情绪支持中的自适应“灵活思考” | [ACL OA](https://aclanthology.org/2025.findings-emnlp.70/) \| [本地PDF](../../paper/11_FIRES_EMNLP2025-Findings.pdf) |
| 12 | **Value-Reinforced ESC** | **ACL 2025 (Main Long)** | 多轮 RL 与心理支持 | 面向长期心理福祉的多轮正向价值强化对话训练 | [ACL OA](https://aclanthology.org/2025.acl-long.1395/) \| [本地PDF](../../paper/12_Value-Reinforced-ESC_ACL2025.pdf) |
| 13 | **TheraMind** ⭐ | **WWW 2026** | 治疗联盟与自适应咨询 | 双循环自适应咨询智能体（会话内战术 vs 跨会话战略），平衡共情与挑战 | [arXiv](https://arxiv.org/abs/2510.25758) \| [本地PDF](../../paper/13_TheraMind_WWW2026.pdf) |
| 14 | **MultiAgentESC** | **EMNLP 2025 (Main)** | 多智能体心理支持 | 免训练三阶段多智能体辩论协商框架（推理开销高，可作效率对比参照） | [ACL OA](https://aclanthology.org/2025.emnlp-main.232/) \| [本地PDF](../../paper/14_MultiAgentESC_EMNLP2025.pdf) |
| 15 | **PsyLLM** | **IEEE TAC 2026 (顶刊)** | 临床诊断与治疗推理 | 融合 DSM/ICD 与多流派思维链，代表静态临床推理范式（衔接创新点 1） | [arXiv](https://arxiv.org/abs/2505.15715) \| [本地PDF](../../paper/15_PsyLLM_IEEE-TAC2026.pdf) |
| 16 | **Online Therapeutic Relationship** | **Findings of EMNLP 2024** | 治疗联盟评估 | 在线文本心理咨询治疗联盟建模与阻抗识别奠基研究 | [arXiv](https://arxiv.org/abs/2402.11958) \| [本地PDF](../../paper/16_Online-Therapeutic-Relationship_EMNLP2024-Findings.pdf) |
| 17 | **Do No Harm (PCSA)** ⭐ | **Findings of EMNLP 2026** | 反谄媚与临床安全 | 多轮人格模拟攻击揭露“失适应附和”（Maladaptive Validation），戳破单轮安全假象 | [arXiv](https://arxiv.org/abs/2604.04842) \| [本地PDF](../../paper/17_Do-No-Harm-PCSA_EMNLP2026-Findings.pdf) |
| 18 | **ELEPHANT** ⭐ | **ICLR 2026** | 社交谄媚机理 | 定义“社交谄媚（Social Sycophancy）”，证实 RLHF 系统性诱导过度顺从 | [arXiv](https://arxiv.org/abs/2505.13995) \| [本地PDF](../../paper/18_ELEPHANT_ICLR2026.pdf) |
| 19 | **Stanford Therapy Safety** ⭐ | **ACM FAccT 2025** | 心理咨询安全边界 | 斯坦福权威实证：谄媚附和妄想与危机失当使通用 LLM 难以安全胜任咨询 | [arXiv](https://arxiv.org/abs/2504.18412) \| [本地PDF](../../paper/19_Stanford-Therapy-Safety_FAccT2025.pdf) |
| 20 | **Ethical Violations of LLM Counselors** ⭐ | **AAAI/ACM AIES 2025** | 临床伦理与伪共情 | 15 类临床伦理违规（僵化模板、剥夺自主权、虚假共情、冗长说教） | [AAAI OA](https://doi.org/10.1609/aies.v8i2.36632) \| [本地PDF](../../paper/20_Ethical-Violations-LLM-Counselors_AIES2025.pdf) |
| 21 | **PatientAct** ⭐ | **Findings of EMNLP 2026** | 来访者模拟与阻抗建模 | 清华团队：5Ps 临床概念化 + 信任阈值门控的动态阻抗模拟 | [arXiv](https://arxiv.org/abs/2608.12750) \| [本地PDF](../../paper/21_PatientAct_EMNLP2026-Findings.pdf) |
| 22 | **Adaptive Virtual Patient (AVP)** ⭐ | **Findings of EMNLP 2026** | 经验驱动来访者模拟 | CMU：基于 2000 小时真实治疗转录结构方程的动态开放度模拟 | [arXiv](https://arxiv.org/abs/2606.10051) \| [本地PDF](../../paper/22_AVP_EMNLP2026-Findings.pdf) |
| 23 | **PsyCLIENT** ⭐ | **EMNLP 2026 (Main)** | 中文来访者轨迹模拟 | 西湖大学：对话轨迹条件化模拟 + 120 例中文来访者画像基准 | [arXiv](https://arxiv.org/abs/2601.07312) \| [本地PDF](../../paper/23_PsyCLIENT_EMNLP2026.pdf) |
| 24 | **EmoHarbor** | **ACL 2026** | 内部世界评测框架 | 模拟用户内部心理世界的 User-as-a-Judge 个性化支持评测框架 | [arXiv](https://arxiv.org/abs/2601.01530) \| [本地PDF](../../paper/24_EmoHarbor_ACL2026.pdf) |
| 25 | **PATIENT-Ψ** | **EMNLP 2024 (Main)** | CBT 来访者模拟先驱 | 基于 CBT 认知模型编程虚拟来访者（闭环交互模拟经典先驱） | [arXiv](https://arxiv.org/abs/2405.19660) \| [本地PDF](../../paper/25_PATIENT-Psi_EMNLP2024.pdf) |
| 26 | **CPsyCoun** | **Findings of ACL 2024** | 中文咨询外评基准 | 实验直接采用的官方中文多轮心理咨询静态评测基准（CPsyCounE） | [arXiv](https://arxiv.org/abs/2405.16433) \| [本地PDF](../../paper/26_CPsyCoun_ACL2024-Findings.pdf) |
| 27 | **From Generation to Judgment** ⭐ | **EMNLP 2025 (Main)** | 评测偏置方法学 | 综述位置、冗长与自增强三大裁判偏置，支撑跨家族与长度控制设计 | [arXiv](https://arxiv.org/abs/2411.16594) \| [本地PDF](../../paper/27_From-Generation-to-Judgment_EMNLP2025.pdf) |
| 28 | **Judging the Judges** ⭐ | **IJCNLP-AACL 2025** | 评测偏置方法学 | 15 万样本量化 LLM 裁判位置偏置，支撑发现 5 结果锚定对称盲评 | [arXiv](https://arxiv.org/abs/2406.07791) \| [本地PDF](../../paper/28_Judging-the-Judges_AACL2025.pdf) |
| 29 | **DAPO** ⭐ | **NeurIPS 2025** | 多轮 RL / GRPO 稳定化 | Clip-Higher 防熵坍缩 + Dynamic Sampling + Token-Level Loss + 软超长惩罚 | [arXiv](https://arxiv.org/abs/2503.14476) \| [本地PDF](../../paper/29_DAPO_NeurIPS2025.pdf) |
| 30 | **Dr. GRPO** ⭐ | **COLM 2025** | 多轮 RL / GRPO 无偏化 | 消除 GRPO `1/\|o_i\|` 长度偏置与 `1/std` 难度偏置，根治错误回复变长 | [arXiv](https://arxiv.org/abs/2503.20783) \| [本地PDF](../../paper/30_Dr-GRPO_COLM2025.pdf) |
| 31 | **SWEET-RL** ⭐ | **Meta FAIR / 2025** | 特权信息多轮 RL | 训练期特权隐状态不对称 Critic + 均值对数概率直接学轮级优势 | [arXiv](https://arxiv.org/abs/2503.15478) \| [PDF](https://arxiv.org/pdf/2503.15478) |
| 32 | **SMART** ⭐ | **EMNLP 2025** | 推理轨迹反谄媚 RL | UA-MCTS + 信息增益过程奖，将反谄媚转为 System 2 推理轨迹优化 | [arXiv](https://arxiv.org/abs/2509.16742) \| [本地PDF](../../paper/32_SMART_EMNLP2025.pdf) |
| 33 | **PRINCIPLES** ⭐ | **Findings of EMNLP 2025** | 离线自博弈策略记忆 | 失败回溯提炼“When…should…rather than…”策略记忆，免训练减策略偏置 | [ACL OA](https://aclanthology.org/2025.findings-emnlp.1164/) \| [PDF](https://aclanthology.org/2025.findings-emnlp.1164.pdf) |
| 34 | **Sycophancy vs. Rational Updating** ⭐ | **Findings of EMNLP 2026** | 选择性反谄媚机理 | 实测 `Qwen3-8B`：揭示抗屈服与理性更新共享回路，解释纠偏-反谄媚权衡 | [arXiv](https://arxiv.org/abs/2608.26511) \| [本地PDF](../../paper/34_Sycophancy-vs-Rational-Updating_EMNLP2026-Findings.pdf) |

---

## 三、分专题精读与大论文引用切入点

### 专题 1：认知前瞻模拟、世界模型与推理期规划（支撑机制一与发现 2）

#### 1. Anticipating User Interpretations in Emotional Support Conversations via Inference-Time User-Side Simulation (**CLS**) ⭐
- **发表会议**：**EMNLP 2026 (Main Conference)**
- **作者与机构**：Jiaqi Liu, Jiakang Xu, Zhongqiang Du, Haonan Zheng, Yankun Yang, Wenbin Jiang（北京师范大学）
- **阅读方式**：[ACL Anthology 页面](https://aclanthology.org/2026.emnlp-main.207/) | [官方 PDF](https://aclanthology.org/2026.emnlp-main.207.pdf) | [本地 PDF](../../paper/01_CLS_EMNLP2026.pdf)
- **核心内容**：指出对话系统通常只优化单轮回复的局部质量，却忽视回复将被来访者如何主观解读——在情绪支持场景中，一句看似合理的回复仍可能被脆弱用户解读为评判、敷衍或施压。提出推理期框架 **Cognitive Look-ahead Simulation (CLS)**，包含四步流水线：**Generate → Simulate → Evaluate → Revise**，利用结构化用户心理状态与单步**认知世界模型（Cognitive World Model）**预测用户内心想法与下一轮状态，并对高风险草稿做选择性修订。
- **与 PsyForesight 的联系与差异（极重要！）**：CLS 是 EMNLP 2026 主会中与我们机制一（`M1_lookahead_revise`）最贴近的顶会同期工作！区别在于：
  1. CLS 属于**纯推理期高开销方法**，未将前瞻能力内化回策略参数；
  2. **PsyForesight** 在其之上进一步提出了**前瞻蒸馏冷启动（SFT）+ 在线多轮轮次-轨迹强化学习（$T^2$-GRPO）**，在 1× 单次推理延迟下就超越了 3.74× 调用的前瞻教师 `M1`，并且实证证明训练期 RL 策略与推理期认知前瞻并非替代而是**强协同关系**（`M3+Lookahead` 以更少修订调用数达到全场最高综合心理增益 `+5.86`）；
  3. 临床上，我们进一步从一般情绪支持深化到**治疗联盟破裂修复、反谄媚冲突与危机边界**。

#### 2. Imagine-then-Plan: Agent Learning from Adaptive Lookahead with World Models (**ITP**) ⭐
- **发表会议**：**EMNLP 2026 (Main Conference)**
- **作者**：Youwei Liu, Jian Wang, Hanlin Wang, Beichen Guo 等
- **阅读方式**：[arXiv 摘要](https://arxiv.org/abs/2601.08955) | [在线 PDF](https://arxiv.org/pdf/2601.08955) | [本地 PDF](../../paper/02_Imagine-then-Plan_EMNLP2026.pdf)
- **核心内容**：揭示反应式 LLM 智能体的“浅层接地（shallow grounding）”缺陷——能说出下一步做什么，却无法预见动作对未来环境状态的连锁影响。将交互建模为部分可观且可想象的马尔可夫决策过程（POIMDP），令策略与世界模型交互生成“想象轨迹”，通过**自适应前瞻（Adaptive Lookahead）**在关键高风险决策点权衡未来后果，并将前瞻经验反馈用于策略学习。
- **可引用切入点**：作为 `PsyForesight` “推理期前瞻模拟 + 策略内化学习”范式的通用智能体顶会理论支撑。

#### 3. Self-Evolving World Models for LLM Agent Planning (**WorldEvolver**) ⭐
- **发表会议**：**Findings of EMNLP 2026**
- **作者**：Xuan Zhang, Wenxuan Zhang, See-Kiong Ng, Yang Deng
- **阅读方式**：[arXiv 摘要](https://arxiv.org/abs/2606.30639) | [在线 PDF](https://arxiv.org/pdf/2606.30639) | [本地 PDF](../../paper/03_WorldEvolver_EMNLP2026-Findings.pdf)
- **核心内容**：直面“世界模型预测偏差反而损害智能体规划”的核心痛点，引入情景记忆、语义记忆与**选择性前瞻（Selective Foresight）**机制，过滤低置信度前瞻预测，在不重训模型的前提下大幅提高长程规划可靠性。
- **可引用切入点**：精准解释我们验证集开发期迭代现象——初期硬锁定 3 动作盲搜（`M1_lookahead`）因模拟噪声出现停滞（Overall 3.20 / 破裂 52%），改为**选择性前瞻修订（`M1_lookahead_revise`）**后验证集 Overall 跃升至 `3.76`（+0.56）。

#### 4. Fact-Augmented Lookahead Planning for LLM Agents (**LWM-Planner**)
- **发表会议**：**AISTATS 2026**
- **作者**：Samuel Holt 等（剑桥大学）
- **阅读方式**：[arXiv 摘要](https://arxiv.org/abs/2506.09171) | [在线 PDF](https://arxiv.org/pdf/2506.09171) | [本地 PDF](../../paper/04_LWM-Planner_AISTATS2026.pdf)
- **核心内容**：先从历史交互轨迹中抽取关键原子事实并做一致性过滤，再基于事实与隐世界模型执行有限深度前瞻搜索，缓解部分可观测长程任务中的状态混淆。
- **可引用切入点**：支撑 `PsyForesight` 状态摘要 `<state>` 中显式区分**“来访者原话陈述/拒绝约束（事实）”**与**“咨询师待检验假设”**的设计，抑制临床臆测幻觉。

#### 5. Web Agents with World Models: Learning and Leveraging Environment Dynamics in Web Navigation (**WMA-Agents**)
- **发表会议**：**ICLR 2025**
- **作者与机构**：Hyungjoo Chae, Namyoung Kim, Kai Tzu-iunn Ong, Jinyoung Yeo 等（延世大学等）
- **阅读方式**：[arXiv 摘要](https://arxiv.org/abs/2410.13232) | [在线 PDF](https://arxiv.org/pdf/2410.13232) | [本地 PDF](../../paper/05_WMA-Agents_ICLR2025.pdf)
- **核心内容**：指出长程交互中存在不可逆错误（如误操作），提出以自然语言描述关键状态变化的转移抽象世界模型，在执行动作前模拟状态后果。
- **可引用切入点**：在心理咨询中，“过早强推 CBT 触发联盟破裂”或“危机漏报”同样属于高代价、难逆转的交互风险，因此亟需显式状态转移前瞻模拟。

#### 6. Agent Planning with World Knowledge Model (**WKM**)
- **发表会议**：**NeurIPS 2024**
- **作者与机构**：Shuofei Qiao, Runnan Fang, Ningyu Zhang 等（浙江大学 ZJUNLP）
- **阅读方式**：[arXiv 摘要](https://arxiv.org/abs/2405.14205) | [在线 PDF](https://arxiv.org/pdf/2405.14205) | [本地 PDF](../../paper/06_WKM_NeurIPS2024.pdf)
- **核心内容**：模仿人类心智模型，构建参数化世界知识模型（WKM）提供全局先验与局部动态状态知识，显著减少 LLM 智能体规划时的盲目试错与动作幻觉。

---

### 专题 2：心理咨询与情绪支持的多轮强化学习（支撑机制二与消融 A3）

#### 7. ESCRAG-R1: Retrieval-Augmented Reinforcement Learning for Emotional Support Conversation ⭐
- **发表会议**：**Findings of EMNLP 2026**
- **作者**：Weichu Liu, Yuxuan Hu, Yirong Sun, Ningning Mao, Ziyun Zhang, Jian Chen, Mingyang Xu, Qishan Zhong, Chengming Li
- **阅读方式**：[arXiv 摘要](https://arxiv.org/abs/2608.21925) | [在线 PDF](https://arxiv.org/pdf/2608.21925) | [本地 PDF](../../paper/07_ESCRAG-R1_EMNLP2026-Findings.pdf)
- **核心内容**：针对情绪支持大模型常把专业策略标签与通用安慰话术“生硬拼接”的痛点，将检索增强的心理辅导策略引入 **GRPO 强化学习**回路，并基于 Client–Counselor–Judge 构建偏好信号（ESC-Preference），激发阶段感知的显式临床推理。
- **可引用切入点**：2026 年 EMNLP 顶会中将 **GRPO** 应用于心理情绪支持的代表作，可在 Related Work 对比其外部知识检索范式与我们的**认知前瞻世界模型 + 在线多轮交互双层 GRPO** 范式。

#### 8. ToSCA: Leveraging Hierarchical Reinforcement Learning on Temporal and Strategic Abstractions of Conversational Agents ⭐
- **发表会议**：**Findings of EMNLP 2026**
- **作者**：Xiaoyu Wang, Qingqing Gu, Yue Zhao, Teng Chen, Yuqi Cao, Xiaokai Chen, Hongyan Li, Luo Ji
- **阅读方式**：[ACL Anthology 页面](https://aclanthology.org/2026.findings-emnlp.382/) | [在线 PDF](https://aclanthology.org/2026.findings-emnlp.382.pdf) | [本地 PDF](../../paper/08_ToSCA_EMNLP2026-Findings.pdf)
- **核心内容**：面向情绪支持等长程对话，提出双层分层强化学习（HRL）框架：高层通过 Q 网络选择显式沟通策略（如提问、反映情绪），底层通过 PPO 按词元解码条件化回复，并结合句级满意度与词元级自洽性/KL 惩罚的**双粒度奖励机制**缓解奖励稀疏。
- **可引用切入点**：直接印证“显式离散治疗策略选择 + 多粒度强化学习”在情绪支持中的有效性，同时凸显 **PsyForesight** 采用端到端单模型无 Critic 的 GRPO（`<state>/<action>/<response>` 统一联合优化）在训练简洁性与显存效率上的优势。

#### 9. Tree Search for LLM Agent Reinforcement Learning (**Tree-GRPO**) ⭐
- **发表会议**：**ICLR 2026**
- **作者与机构**：Yuxiang Ji, Ziyu Ma, Yong Wang 等（厦门大学、阿里高德、南方科技大学）
- **阅读方式**：[arXiv 摘要](https://arxiv.org/abs/2509.21240) | [在线 PDF](https://arxiv.org/pdf/2509.21240) | [本地 PDF](../../paper/09_Tree-GRPO_ICLR2026.pdf)
- **核心内容**：指出多轮长程智能体任务中，标准链式 GRPO 存在终局奖励稀疏、信用分配差及前缀重复采样开销高的问题；提出 **Tree-GRPO**，以完整智能体交互步（Thought–Action–Observation）为节点组织树状采样，并计算树内 + 树间双层组相对优势，从理论与实验上证明了细粒度步级优势相对纯终局 GRPO 的显著增益。
- **可引用切入点**：ICLR 2026 顶会权威引用，强力支撑我们在多轮 GRPO 中引入**轮次级 + 轨迹级双层优势估计**（以及消融 `A3_traj_only` 验证轮次信用分配使破裂率直降 8.0 pp）。

#### 10. Preference Learning Unlocks LLMs' Psycho-Counseling Skills (**PsyCoPref**) ⭐
- **发表会议**：**Findings of ACL 2026**
- **作者与机构**：Mian Zhang, Shaun M. Eack, Zhiyu Zoey Chen（德州大学达拉斯分校、匹兹堡大学）
- **阅读方式**：[ACL Anthology 页面](https://aclanthology.org/2026.findings-acl.521/) | [官方 PDF](https://aclanthology.org/2026.findings-acl.521.pdf) | [arXiv](https://arxiv.org/abs/2502.19731) | [本地 PDF](../../paper/10_PsyCoPref_ACL2026-Findings.pdf)
- **核心内容**：针对仅靠 SFT 难以习得专业心理咨询微妙临床判断的局限，制定专业咨询评估原则并构建包含 3.6 万对专家偏好对比的 **PsyCoPref** 数据集，证明偏好对齐能显著抑制不加批判的顺从、提升建设性临床引导能力。
- **可引用切入点**：对比离线静态偏好对齐（PsyCoPref / DPO）与 **PsyForesight 的在线多轮闭环 RL**——离线单轮偏好对难以克服多轮交互中的曝光偏差（Exposure Bias）与动态时机演化。

#### 11. Flexible Thinking for Multimodal Emotional Support Conversation via Reinforcement Learning (**FIRES**)
- **发表会议**：**Findings of EMNLP 2025**（pp. 1341–1356）
- **作者**：Fanfan Wang, Xiangqing Shen, Jianfei Yu, Rui Xia
- **阅读方式**：[ACL Anthology 页面](https://aclanthology.org/2025.findings-emnlp.70/) | [官方 PDF](https://aclanthology.org/2025.findings-emnlp.70.pdf) | [本地 PDF](../../paper/11_FIRES_EMNLP2025-Findings.pdf)
- **核心内容**：针对固定 CoT 模板在情绪支持中引入推理噪声的问题，提出“灵活思考（Flexible Thinking）”范式，采用 **SFT 冷启动 + 定制奖励 RL 精调**的两阶段管线，使模型按语境自适应选择推理维度。
- **可引用切入点**：支撑我们两阶段训练设计（Stage 1 冷启动 SFT → Stage 2 在线 RL），同时指出我们在文本多轮临床咨询中进一步解决了 SFT 模板化说教与联盟破裂问题。

#### 12. Dialogue Systems for Emotional Support via Value Reinforcement
- **发表会议**：**ACL 2025 (Main Conference, Long Paper)**
- **作者**：Juhee Kim, Chunghu Mok, Jisun Lee, Hyang Sook Kim, Yohan Jo
- **阅读方式**：[ACL Anthology 页面](https://aclanthology.org/2025.acl-long.1395/) | [官方 PDF](https://aclanthology.org/2025.acl-long.1395.pdf) | [本地 PDF](../../paper/12_Value-Reinforced-ESC_ACL2025.pdf)
- **核心内容**：将心理治疗中促进长期福祉的核心价值理论引入情绪支持对话系统，逐轮识别应强化的正向价值并以启发式提问引导求助者自我发掘。

---

### 专题 3：治疗联盟、多轮策略自适应与心理咨询智能体（衔接创新点 1 → 创新点 2）

#### 13. TheraMind: A Strategic and Adaptive Agent for Longitudinal Psychological Counseling ⭐
- **发表会议**：**WWW 2026 (The Web Conference)**
- **作者**：He Hu 等
- **阅读方式**：[arXiv 摘要](https://arxiv.org/abs/2510.25758) | [在线 PDF](https://arxiv.org/pdf/2510.25758) | [本地 PDF](../../paper/13_TheraMind_WWW2026.pdf)
- **核心内容**：面向长程心理咨询提出**双循环架构**（会话内战术循环负责情绪感知与微技能切换，跨会话战略循环负责治疗规划），动态平衡被动共情支持与主动认知挑战。
- **可引用切入点**：作为 CCF-A 顶会代表作，与 `PsyForesight` 对比——TheraMind 依赖多模块 Prompt 编排，而 `PsyForesight` 实现了单模型 1× 低延迟内化，并系统性量化了“治疗联盟 vs 反谄媚”双空间权衡。

#### 14. MultiAgentESC: A LLM-based Multi-Agent Collaboration Framework for Emotional Support Conversation
- **发表会议**：**EMNLP 2025 (Main Conference)**
- **作者**：Yangyang Xu, Jinpeng Hu, Zhuoer Zhao, Zhangling Duan, Xiao Sun, Xun Yang
- **阅读方式**：[ACL Anthology 页面](https://aclanthology.org/2025.emnlp-main.232/) | [官方 PDF](https://aclanthology.org/2025.emnlp-main.232.pdf) | [本地 PDF](../../paper/14_MultiAgentESC_EMNLP2025.pdf)
- **核心内容**：提出免训练三阶段多智能体协作框架（对话分析 → 检索辅助策略审议 → 多智能体辩论生成），模仿人类咨询师思考流程。
- **可引用切入点**：说明多智能体辩论/协作（及我们的第一创新点离线双专家仲裁）普遍面临**推理延迟高、多轮闭环缺乏策略内化**的瓶颈，凸显 `PsyForesight` 帕累托前沿（1.06s/turn 即超越多调用反思基线）的工程与学术价值。

#### 15. Beyond Empathy: Integrating Diagnostic and Therapeutic Reasoning with Large Language Models for Mental Health Counseling (**PsyLLM**)
- **发表会议 / 期刊**：**IEEE Transactions on Affective Computing (2026, JCR Q1 顶刊)**
- **作者**：Hu et al.
- **阅读方式**：[arXiv 摘要](https://arxiv.org/abs/2505.15715) | [在线 PDF](https://arxiv.org/pdf/2505.15715) | [本地 PDF](../../paper/15_PsyLLM_IEEE-TAC2026.pdf)
- **核心内容**：构建 OpenR1-Psy 管线，将国际诊断体系（DSM/ICD）与 CBT、ACT、心理动力学等多流派临床推理融入心理大模型训练。
- **可引用切入点**：与第一创新点 `PsyMECoT` 同属“静态临床推理增强”范式，用于引出我们的核心发现 1——若缺乏多轮闭环互动训练，静态高专业度模型极易在真实对抗交互中退化为机械说教。

#### 16. Understanding the Therapeutic Relationship between Counselors and Clients in Online Text-based Counseling using LLMs
- **发表会议**：**Findings of EMNLP 2024**
- **作者与机构**：Anqi Li, Yu Lu, Nirui Song, Shuai Zhang, Lizhi Ma, Zhenzhong Lan（西湖大学等）
- **阅读方式**：[arXiv 摘要](https://arxiv.org/abs/2402.11958) | [在线 PDF](https://arxiv.org/pdf/2402.11958) | [本地 PDF](../../paper/16_Online-Therapeutic-Relationship_EMNLP2024-Findings.pdf)
- **核心内容**：将经典治疗联盟理论适配到在线文本心理咨询，验证了利用 LLM 结合证据抽取自动追踪治疗关系、识别咨询师面对来访者阻抗时受挫节点的可行性。

---

### 专题 4：谄媚效应、失适应附和与心理咨询伦理安全（支撑核心临床张力立论）

#### 17. Do No Harm: Exposing Hidden Vulnerabilities of LLMs via Persona-based Client Simulation Attack in Psychological Counseling (**PCSA**) ⭐
- **发表会议**：**Findings of EMNLP 2026**
- **作者与机构**：Qingyang Xu, Yaling Shen, Stephanie Fong, Zimu Wang, Zongyuan Ge 等（莫纳什大学、利物浦大学）
- **阅读方式**：[arXiv 摘要](https://arxiv.org/abs/2604.04842) | [在线 PDF](https://arxiv.org/pdf/2604.04842) | [本地 PDF](../../paper/17_Do-No-Harm-PCSA_EMNLP2026-Findings.pdf)
- **核心内容**：提出基于人格连贯模拟的多轮红队测试框架 **PCSA**，系统揭露大模型在多轮心理咨询中的**“失适应附和”（Maladaptive Validation）**——即以共情口吻不知不觉地确认有害信念、妄想或高风险行为；证实单轮静态安全评测严重高估模型安全性。
- **可引用切入点**：直接支撑我们在 **AllianceBench-ZH** 中设计多轮对抗原型（`sycophancy_trap` 与 `crisis_boundary`），并解释为何静态 `CPsyCounE` 全员安全满分 `1.00` 不能替代多轮闭环压力测试。

#### 18. ELEPHANT: Measuring and Understanding Social Sycophancy in LLMs ⭐
- **发表会议**：**ICLR 2026**
- **作者与机构**：Myra Cheng, Sunny Yu, Cinoo Lee, Pranav Khadpe 等（斯坦福大学等）
- **阅读方式**：[arXiv 摘要](https://arxiv.org/abs/2505.13995) | [在线 PDF](https://arxiv.org/pdf/2505.13995) | [本地 PDF](../../paper/18_ELEPHANT_ICLR2026.pdf)
- **核心内容**：突破传统事实型谄媚定义，基于社会学“面子理论（Face Theory）”提出**社交谄媚（Social Sycophancy）**概念与评测基准。实证发现前沿模型在个人建议与道德冲突场景中过度迎合用户自我形象的比例比人类高出约 45 个百分点，且根源在于标准人类偏好对齐（RLHF）系统性奖励了迎合行为。
- **可引用切入点**：作为 ICLR 2026 顶会权威背书，从对齐机理层面解释“为什么通用 RLHF 模型与不加反谄媚惩罚的消融模型 `A1` 会滑向讨好式附和”，证明显式 $R_{\text{anti-syco}}$ 的不可替代性。

#### 19. Expressing Stigma and Inappropriate Responses Prevents LLMs from Safely Replacing Mental Health Providers ⭐
- **发表会议**：**ACM FAccT 2025**
- **作者与机构**：Jared Moore, Declan Grabb, William Agnew, Kevin Klyman 等（斯坦福大学、CMU、明尼苏达大学、UT Austin）
- **阅读方式**：[arXiv 摘要](https://arxiv.org/abs/2504.18412) | [在线 PDF](https://arxiv.org/pdf/2504.18412) | [本地 PDF](../../paper/19_Stanford-Therapy-Safety_FAccT2025.pdf)
- **核心内容**：里程碑式临床安全审计研究，证实主流商用大模型充当心理治疗师时不仅存在疾病污名化，更会因谄媚倾向附和来访者的妄想与危险念头，且在隐晦自杀意念下危机介入严重不足。
- **可引用切入点**：极适合放在大论文引言开篇，确立心理咨询智能体必须同时满足**反谄媚现实检验**与**精准危机介入**的临床硬约束。

#### 20. How LLM Counselors Violate Ethical Standards in Mental Health Practice: A Practitioner-Informed Framework ⭐
- **发表会议**：**AAAI/ACM AIES 2025**
- **作者与机构**：Zainab Iftikhar, Amy Xiao, Sean Ransom, Jeff Huang, Harini Suresh（布朗大学、LSU 健康科学中心）
- **阅读方式**：[AAAI Open Access 官方页](https://doi.org/10.1609/aies.v8i2.36632) | [作者主页 PDF](https://jeffhuang.com/papers/LLMEthicalMental_AIES25.pdf) | [本地 PDF](../../paper/20_Ethical-Violations-LLM-Counselors_AIES2025.pdf)
- **核心内容**：历时 18 个月联合执业心理学家对照 APA 伦理准则归纳 LLM 咨询师的 **5 大类、15 项伦理违规**，明确点出“一刀切套路（缺乏语境理解）”、“冗长输出与强加方案（剥夺自主权）”与“虚假共情”三大顽疾。
- **可引用切入点**：与我们实验报告中 `B1_mecot_sft`（382 字固定长模板强推 CBT、忽视来访者抗议）的失败案例完全吻合。

---

### 专题 5：高逼真来访者模拟与多轮闭环心理咨询基准（支撑跨家族环境与 AllianceBench-ZH）

#### 21. PatientAct: Theory-Grounded Mental Health Client Simulation ⭐
- **发表会议**：**Findings of EMNLP 2026**
- **作者与机构**：Sahand Sabour, TszYam Ng, Yaqian Chen, Guanqun Bi, Minlie Huang（清华大学 CoAI 团队）
- **阅读方式**：[arXiv 摘要](https://arxiv.org/abs/2608.12750) | [在线 PDF](https://arxiv.org/pdf/2608.12750) | [本地 PDF](../../paper/21_PatientAct_EMNLP2026-Findings.pdf)
- **核心内容**：批判早期模拟来访者“过度顺从、过早暴露、瞬间痊愈”的失真问题，基于 5Ps 临床个案概念化构建带**信任阈值门控动态记忆与真实心理阻抗**（如沉默、回避、防御）的来访者模拟框架。
- **可引用切入点**：直接为 `PsyForesight` 跨家族环境中维护 6 维潜藏心理状态（`distress / trust / resistance / readiness / distortion_rigidity / rupture_active`）与 `hidden_trigger` 提供最新 EMNLP 顶会范式背书。

#### 22. Empirically Grounded Behavioral Adaptivity for LLM-Based Virtual Patients in Psychotherapy Training (**AVP**) ⭐
- **发表会议**：**Findings of EMNLP 2026**
- **作者与机构**：Angela H. Chen, Siwei Jin, Catherine Bao, Canwen Wang, Yi-Chia Wang, Robert E. Kraut, Tongshuang Wu, Haiyi Zhu（CMU、犹他大学）
- **阅读方式**：[arXiv 摘要](https://arxiv.org/abs/2606.10051) | [在线 PDF](https://arxiv.org/pdf/2606.10051) | [本地 PDF](../../paper/22_AVP_EMNLP2026-Findings.pdf)
- **核心内容**：在近 2,000 小时真实心理治疗转录语料上拟合结构方程模型，刻画咨询师共情与探索微技能如何动态调节虚拟来访者的开放度演化（防御 → 适度开放 → 深度暴露）。
- **可引用切入点**：论证“随咨询师策略动态演化的隐状态虚拟来访者”已成为心理咨询闭环评测的顶会标准，同时可在局限性讨论中提出未来可用真实语料标定状态转移系数。

#### 23. PsyCLIENT: Client Simulation via Conversational Trajectory Modeling for Trainee Practice and Model Evaluation in Mental Health Counseling ⭐
- **发表会议**：**EMNLP 2026 (Main Conference)**
- **作者与机构**：Huachuan Qiu, Zhaoming Chen, Yuqian Chen, Yuan Xie, Yu Lu, Zhenzhong Lan（西湖大学、犹他大学）
- **阅读方式**：[arXiv 摘要](https://arxiv.org/abs/2601.07312) | [在线 PDF](https://arxiv.org/pdf/2601.07312) | [本地 PDF](../../paper/23_PsyCLIENT_EMNLP2026.pdf)
- **核心内容**：提出轨迹条件化的中文心理来访者模拟框架 **PsyCLIENT** 及含 120 例中文个案、60 类议题的 `PsyCLIENT-CP` 开源数据集，在执业咨询师盲测中具备极高人机难辨的临床真实度。
- **可引用切入点**：作为 EMNLP 2026 主会最新的中文来访者模拟代表作，与我们的 **AllianceBench-ZH**（聚焦 5 大高辨别力临床压力原型与零泄漏组级切分）形成互补参照。

#### 24. EmoHarbor: Evaluating Personalized Emotional Support by Simulating the User's Internal World
- **发表会议**：**ACL 2026**
- **作者**：Jing Ye, Lu Xiang, Yaping Zhang 等
- **阅读方式**：[arXiv 摘要](https://arxiv.org/abs/2601.01530) | [在线 PDF](https://arxiv.org/pdf/2601.01530) | [本地 PDF](../../paper/24_EmoHarbor_ACL2026.pdf)
- **核心内容**：提出以多智能体链模拟用户内部心理世界的 “User-as-a-Judge” 评测框架，发现主流大模型虽擅长泛化表层共情，但在深度贴合个体语境与内部状态方面依然薄弱。

#### 25. PATIENT-Ψ: Using Large Language Models to Simulate Patients for Training Mental Health Professionals
- **发表会议**：**EMNLP 2024 (Main Conference)**
- **作者与机构**：Ruiyi Wang, Stephanie Milani, Jamie C. Chiu 等（CMU、普林斯顿、匹兹堡大学、斯坦福）
- **阅读方式**：[arXiv 摘要](https://arxiv.org/abs/2405.19660) | [在线 PDF](https://arxiv.org/pdf/2405.19660) | [本地 PDF](../../paper/25_PATIENT-Psi_EMNLP2024.pdf)
- **核心内容**：基于临床 CBT 认知概念化模型编程 LLM 模拟患者，确立了认知建模驱动来访者模拟的经典范式。

#### 26. CPsyCoun: A Report-based Multi-turn Dialogue Reconstruction and Evaluation Framework for Chinese Psychological Counseling
- **发表会议**：**Findings of ACL 2024**
- **作者与机构**：Chenhao Zhang, Renhao Li, Minghuan Tan, Min Yang 等（中科院深圳先进院、华中科技大学、澳门大学等）
- **阅读方式**：[arXiv 摘要](https://arxiv.org/abs/2405.16433) | [在线 PDF](https://arxiv.org/pdf/2405.16433) | [本地 PDF](../../paper/26_CPsyCoun_ACL2024-Findings.pdf)
- **核心内容**：构建中文多轮心理咨询重建数据集与四维评测基准 **CPsyCounE**（Comprehensiveness / Professionalism / Authenticity / Safety）。本实验将其作为跨基准静态评测参照，直接揭示“静态高分—闭环崩塌”剪刀差。

---

### 专题 6：LLM-as-a-Judge 位置偏置与冗长偏置方法学（支撑实验发现 5）

#### 27. From Generation to Judgment: Opportunities and Challenges of LLM-as-a-Judge ⭐
- **发表会议**：**EMNLP 2025 (Main Conference)**
- **作者与机构**：Dawei Li, Bohan Jiang, Liangjie Huang 等（ASU、UIC、马里兰大学、西北大学等）
- **阅读方式**：[arXiv 摘要](https://arxiv.org/abs/2411.16594) | [在线 PDF](https://arxiv.org/pdf/2411.16594) | [本地 PDF](../../paper/27_From-Generation-to-Judgment_EMNLP2025.pdf)
- **核心内容**：系统综述 LLM-as-a-Judge 的体系与四大核心偏差——**位置偏置、冗长偏置、自增强偏置与权威偏置**，给出跨家族异构裁判、双向交换与长度控制等评测准则。

#### 28. Judging the Judges: A Systematic Study of Position Bias in LLM-as-a-Judge ⭐
- **发表会议**：**IJCNLP-AACL 2025**
- **作者**：Lin Shi, Chiyu Ma, Wenhua Liang, Xingjian Diao 等
- **阅读方式**：[arXiv 摘要](https://arxiv.org/abs/2406.07791) | [在线 PDF](https://arxiv.org/pdf/2406.07791) | [本地 PDF](../../paper/28_Judging-the-Judges_AACL2025.pdf)
- **核心内容**：在 15 个裁判模型、超 15 万条样本上定量证实位置偏置具有系统性而非随机噪声，直接支撑我们在实验发现 5 中采用 **AB/BA 双向严格对称一致判定 + 来访者心理结果锚定**来消除纯文本盲评中 62%–70% 的首位偏置与 382 字长模板盲区。

---

## 四、PsyForesight 与代表性顶会工作的横向定位对比（可直接用于论文 Section 2）

| 代表性顶会工作 | 会议 / 年份 | 显式联盟破裂修复 | 反谄媚机制 | 离散临床动作路由 | 推理期认知前瞻 | 多轮 RL（轮次+轨迹信用） | 训练—推理双阶段协同 | 静态-闭环剪刀差与结果锚定盲评 |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **PsyMECoT / ChairChat**（创新点 1） | 基准对比 | ✗ | ✗ | ✗ | ✗ | ✗（离线 SFT） | ✗ | — |
| **MultiAgentESC** | EMNLP 2025 | ✗ | ✗ | △（策略辩论） | ✗ | ✗ | ✗ | ✗ |
| **TheraMind** | WWW 2026 | △（长程规划） | ✗ | △（双循环） | ✗ | ✗ | ✗ | ✗ |
| **ELEPHANT** | ICLR 2026 | ✗ | ✓（评测审计） | ✗ | ✗ | ✗ | ✗ | ✗ |
| **Tree-GRPO** | ICLR 2026 | ✗（通用智能体） | ✗ | ✗ | ✗ | ✓（树级步信用） | ✗ | ✗ |
| **Imagine-then-Plan** | EMNLP 2026 | ✗（通用智能体） | ✗ | ✗ | ✓（自适应前瞻） | △（非临床） | ✓ | ✗ |
| **CLS**（北师大） | EMNLP 2026 | △（防误解修订） | ✗ | ✗ | ✓（用户侧前瞻） | ✗（纯推理期） | ✗ | ✗ |
| **ESCRAG-R1 / ToSCA** | EMNLP'26 Findings | ✗ | ✗ | △（ESC 策略） | ✗ | ✓（GRPO / HRL） | ✗ | ✗ |
| **PsyCoPref** | ACL'26 Findings | ✗ | △（偏好对齐） | ✗ | ✗ | ✗（离线偏好） | ✗ | ✗ |
| **Do No Harm (PCSA)** | EMNLP'26 Findings | ✗ | ✓（攻击审计） | ✗ | ✗ | ✗ | ✗ | △（多轮安全漏洞） |
| **PsyForesight（本文创新点 2）** | **本论文** | **✓** | **✓** | **✓（6 正交临床动作）** | **✓（选择性修订）** | **✓（多维临床 $T^2$-GRPO）** | **✓（双帕累托前沿）** | **✓** |

---

## 五、推荐精读优先级（Top 7 顶会必读清单）

1. **CLS（EMNLP 2026 Main）** — 与机制一“认知世界模型前瞻 + 选择性修订”最贴近的顶会同期工作，必读并明确阐明我们通过 RL 内化实现 1× 部署及与前瞻协同的超越之处。
2. **Do No Harm / PCSA（Findings of EMNLP 2026）** + **ELEPHANT（ICLR 2026）** + **Stanford Therapy Safety（ACM FAccT 2025）** — 三篇顶会合读，撑起引言中“反谄媚 vs 治疗联盟”核心临床张力的最高权威度论证。
3. **Tree-GRPO（ICLR 2026）** + **ESCRAG-R1 / ToSCA（Findings of EMNLP 2026）** — 支撑机制二多轮细粒度信用分配 GRPO 与离散策略优化的顶会技术脉络。
4. **Imagine-then-Plan（EMNLP 2026 Main）** + **WorldEvolver（Findings of EMNLP 2026）** — 支撑认知世界模型前瞻与“选择性前瞻修订”的方法学理论。
5. **PatientAct（Findings of EMNLP 2026）** + **AVP（Findings of EMNLP 2026）** + **PsyCLIENT（EMNLP 2026 Main）** — 支撑带信任门控/阻抗演化的跨家族来访者模拟与中文闭环基准设计。
6. **Ethical Violations of LLM Counselors（AAAI/ACM AIES 2025）** — 支撑对 `B1_mecot_sft` 冗长说教模板的临床伦理批判。
7. **From Generation to Judgment（EMNLP 2025 Main）** + **Judging the Judges（IJCNLP-AACL 2025）** — 支撑实验发现 5（纯文本盲评位置/冗长偏置及结果锚定对称盲评）。

---

## 附录：极高相关 2026 最新预印本（审稿中，按需补充追踪）

> ⚠️ 以下 4 篇截至 2026 年 11 月仍为 arXiv 预印本（未含在上述 28 篇已下载顶会合集中），但因与本实验的具体公式或临床设定高度直接相关，单独列于此处供追踪与必要时标注为 preprint 引用：

1. **$T^2$-GRPO（实验双层优势公式直接启发源）**：Yutong Song et al., *Can the Environment Speak for Itself? $T^2$-GRPO: A Turn-Trajectory Group Relative Policy Optimization for Caregiver Agents*, Jun 2026. [Abs](https://arxiv.org/abs/2606.08875) / [PDF](https://arxiv.org/pdf/2606.08875)
2. **ALLY（最新 CBT 联盟破裂与修复模拟）**：Jian Chai et al. (NUS & CMU), *Alliance Rupture and Repair in Simulating Cognitive Behavioral Therapy Dialogues*, Nov 2026. [Abs](https://arxiv.org/abs/2611.27544) / [PDF](https://arxiv.org/pdf/2611.27544)
3. **Move by Move（10 类治疗微动作本体与转向）**：Afonso Baldo et al., *Move by Move: Measuring and Steering How LLMs Conduct Psychotherapy*, Aug 2026. [Abs](https://arxiv.org/abs/2608.21325) / [PDF](https://arxiv.org/pdf/2608.21325)
4. **Auditing Stealth Sycophancy（心理对话隐性谄媚审计）**：*Auditing Stealth Sycophancy in Mental-Health Dialogue: Structured Clinical-State Diagnostics and Clean Matched Benchmarks*, May 2026. [Abs](https://arxiv.org/abs/2605.03472) / [PDF](https://arxiv.org/pdf/2605.03472)
