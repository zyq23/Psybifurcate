# 2024–2026 心理健康对话智能体核心文献调研与定位

本文档汇总并核验了与 **PsyForesight（第二创新点）** 最相关的 2024–2026 年代表性论文，用于明确方法创新边界、实验对照设计与论文相关工作撰写。

---

## 1. 第一代：单轮/多专家协同与可解释 CoT（基础与第一创新点对照）

1. **ESConv** — Liu et al., *Towards Emotional Support Dialog Systems*, ACL-IJCNLP 2021. (Helping Skills Theory 支持策略基础)
2. **CPsyCoun** — Zhang et al., *CPsyCoun: A Report-based Multi-turn Dialogue Reconstruction and Evaluation Framework for Chinese Psychological Counseling*, Findings of ACL 2024. (中文报告重构框架与 `CPsyCounE` 评测基准)
3. **ESCoT** — Zhang et al., *ESCoT: Towards Interpretable Emotional Support Dialogue Systems*, ACL 2024. (情绪-策略显式思维链)
4. **PsyMECoT（本论文第一创新点）** — Zhang et al., *PsyMECoT: Internalizing Multi-Expert Chain-of-Thought for Interpretable Mental Health Support* (`paper312.pdf`). (CBT + 人本专家离线协作与 Chair Agent 内化 CoT)
5. **MultiAgentESC** — Xu et al., *MultiAgentESC: A LLM-based Multi-Agent Collaboration Framework for Emotional Support Conversation*, EMNLP 2025. (免训练三阶段分析-商议-生成多智能体框架)
6. **MIND** — *MIND: Multi-agent INner Dialogue*, Findings of EMNLP 2025. (多角色内心对话式心理支持)
7. **CPsDD / CADSS** — Shi et al., *Toward Real-World Chinese Psychological Support Dialogues: CPsDD Dataset and a Co-Evolving Multi-Agent System*, arXiv:2507.07509, 2025. (Profiler/Summarizer/Planner/Supporter 中文四角色流水线)

---

## 2. 第二代：状态建模、阶段控制与过程修订（主要近邻与边界划分）

8. **Qixin** — Chen et al., *Stage-Aware Controllable Dialogue Generation for CBT-Based Psychological Support*, Findings of EMNLP 2026. (以 CBT 预设阶段为控制信号，多智能体合成并内化至 Qwen3-14B)
9. **PsyProbe** — Park et al., *PsyProbe: Proactive and Interpretable Dialogue through User State Modeling for Exploratory Counseling*, arXiv:2601.19096, 2026. (探索阶段 PPPPPI 状态、信息缺口与动机访谈提问修订)
10. **DMT-CBT** — Liu et al., *DMT-CBT: Longitudinal Therapeutic State Modeling for CBT Counseling*, arXiv:2606.03132, 2026. (跨会话部分可观测动态治疗状态建模)
11. **StageWell** — Wang et al., *StageWell: A Process-Aligned Chinese Corpus for Positive-Psychology Support Dialogue*, arXiv:2608.29326, 2026. (中文六阶段过程对齐与局部修复偏好对)
12. **PsychēChat** — Xia et al., *PsychēChat: An Empathic Framework Focused on Emotion Shift Tracking and Safety Risk Analysis in Psychological Counseling*, EMNLP 2026. (跨轮情绪漂移追踪 + 安全风险分析，比较 Agent Mode 与单模型 CoT)
13. **Graph2Counsel** — Mandal et al., *Graph2Counsel: Clinically Grounded Synthetic Counseling Dialogue Generation from Client Psychological Graphs*, EMNLP 2026. (基于来访者心理图谱合成多轮咨询对话)

---

## 3. 第三代（2026 核心前沿）：认知前瞻、多轮 RL、时机/反谄媚与模拟校准（直接支撑 PsyForesight）

14. **CLS** — Liu et al., *Anticipating User Interpretations in Emotional Support Conversations via Inference-Time User-Side Simulation*, EMNLP 2026.
    - **启发与差异**：提出 Generate–Simulate–Evaluate–Revise 推理期认知世界模型，预判用户主观解读。但它仅在推理期做高延迟通用 ESC 文本改写，未引入多流派临床动作空间，也未通过多轮强化学习内化降低推理成本。
15. **AuroraCounsel** — Zhu et al., *AuroraCounsel: A Multi-Agent Large Language Model Collaboration Framework for Psychological Counseling*, EMNLP 2026.
    - **启发与差异**：情绪驱动动态路由 + GRPO 优化提问节奏。但它以负面情绪静态触发反思，未对**治疗联盟破裂/阻抗**与**谄媚 vs 挑战**临床张力建模，也无推理期前瞻世界模型。
16. **T²-GRPO** — *Can the Environment Speak for Itself? T²-GRPO: A Turn-Trajectory Group Relative Policy Optimization for Caregiver Agents*, arXiv:2606.08875, 2026.
    - **启发与差异**：提出利用环境状态转移构造轮级与轨迹级双层组相对优势的 GRPO 训练框架，直接启发 PsyForesight 的多轮环境反馈信用分配机制。
17. **Remembering Is Not Enough** — Min et al., *Remembering Is Not Enough: Evaluating Timing and Omission in Longitudinal AI Mental Health Support*, arXiv:2611.08721, 2026.
    - **启发与差异**：指出仅有记忆远远不够，长程心理支持中的核心失误是**干预时机错误（过早/过晚）与跟进遗漏**，直接支撑 PsyForesight 将 Timing & Readiness 作为核心优化与评测维度。
18. **MASC** — Peng et al., *MASC: A Multi-Agent Self-Calibration Framework with Latent Construct Alignment for Consistent Client Role-Playing in Psychological Counseling*, arXiv:2610.08250, 2026；及 **PsyCLIENT**（EMNLP 2026）。
    - **启发与差异**：强调模拟来访者必须维护稳定的潜在人格构念与轮次隐状态，避免“过度顺从模型建议”。PsyForesight 的 `GLM-4-9B-0414` 跨家族来访者环境显式维护隐式抗拒度、联盟信任度与触发条件。
19. **MindGuard** (arXiv:2602.00950, 2026) & **SIM-VAIL** (*Nature Medicine*, 2026) & **Sycophancy/Rupture in AI Therapy Studies (2025–2026)**。
    - **启发与差异**：揭示 LLM 咨询师普遍存在“谄媚迎合认知扭曲（Sycophancy）”与“僵硬安全脚本导致联盟破裂”的双重风险，确立了 PsyForesight 将 **Anti-Sycophancy** 与 **Alliance Repair** 置于同一 Pareto 权衡框架的临床价值。
20. **PsychAgent** (arXiv:2604.00931, 2026) & **PsyEvo** (arXiv:2610.02885, 2026)。
    - **启发与差异**：代表离线/测试时自进化咨询智能体趋势，验证了交互经验回流优化策略的必要性。

---

## 4. PsyForesight 的清晰差异化定位

> **PsyForesight** 并非再造一个“静态多角色提示流水线”或“固定 CBT 阶段标注器”，而是瞄准多轮心理咨询中 **“谄媚迎合 ↔ 过早干预致联盟破裂”** 的核心临床张力，将**多流派动作空间上的推理期认知前瞻（Cognitive Lookahead）**与**跨家族闭环环境下的多轮轮-轨强化学习（Turn-Trajectory GRPO）**结合起来，把昂贵的前瞻规划能力内化进单个轻量模型（`Qwen3-8B`），在单次前向推理延迟下实现更优的多轮联盟保持、干预时机把控、反谄媚能力与治疗进展。
