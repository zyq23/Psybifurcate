# PsyForesight v2 全面升级与顶会级实验补强实施方案

## Goal Description

本计划针对前期独立审计暴露的全部 **6 项 P0 级致命硬伤** 与 **3 项 P1 级重要缺口**，对大论文第二创新点 **PsyForesight** 进行系统性架构升级、算法缺陷修复、基准数据清洗重建与严格解耦评测，使实验体系同时满足 **ACL / EMNLP / NeurIPS 投稿标准** 与 **博士/硕士大论文高标准盲审要求**。

### 核心方法论升级（与 2026 前沿 `CLS` / `T²-GRPO` 形成清晰增量）
1. **彻底消除测试期白盒 Oracle 泄漏与七合一单模型循环**：构建 **四家族严格解耦架构**（策略与自托管世界模型 `Qwen3-8B` + `WM-LoRA`｜训练环境与训练奖励 `GLM-4-9B-0414`｜留出 OOD 测试来访者模拟器 `InternLM3-8B-Instruct`｜留出纯文本临床裁判与对称盲评裁判 `Gemma-3-12B-IT` / `Gemma-2-9B-IT` + `InternLM2.5-20B-Chat` 复核）。
2. **可部署自托管认知世界模型（`Qwen3-8B-WM-LoRA`）**：仅用训练集交互动态微调策略自托管的世界模型 LoRA（与策略共享单卡显存、零额外 9B 权重、零测试环境访问），解决 `CLS` 依赖特权外部大模型的部署瓶颈。
3. **安全否决双层轨迹强化学习（`SV-T²-GRPO`）**：修复 v1 的 5 处 RL 实现 Bug（Dropout 错配、重分词/强拼 EOS、有放回抽样、4/5 轮错配、2 样本噪声选模），引入 **二元硬安全否决（Hard Safety Veto）**、**中心秩归一化优势**、**动作-回复忠实度与语言纯净度约束**、**临床深度正则化冷启动混合**，彻底扭转三组消融倒挂与 `CPsyCounE` 专业度退化。
4. **高质量临床基准与可信评估体系（`AllianceBench-ZH v2` + `CPsyCounE` 静态/交互双测 + 0 污染人工盲评包）**：清洗扩充至 `200 train / 50 val / 100 test`，100% 夯实 `crisis_boundary` 真危机/安全对照子类型，引入独立二元危机两要素审计器与纯文本对称盲评，补充公平 `B1`、`ChairChat`、`离线 DPO`、等算力 `3× Best-of-N`、3 随机种子、第二主干泛化（`Yi-1.5-9B-Chat`）及 Holm-Bonferroni / BH-FDR 多重比较校正。

> [!IMPORTANT]
> **非破坏性版本隔离原则**：所有现有 v1 产物（`runs/scenarios_v1/`、`runs/sft_data_v1/`、`runs/checkpoints/`、`runs/eval_final_v1/`）将保持 **100% 原样只读不动**；所有 v2 新数据、新权重与新评测结果均写入独立的 `runs/scenarios_v2/`、`runs/sft_data_v2/`、`runs/checkpoints_v2/`、`runs/eval_final_v2/` 目录，便于前后版本随时对照回溯。

```mermaid
flowchart TB
    subgraph F1["Family 1: Qwen (Policy + Self-Hosted WM)"]
        P["Qwen3-8B Policy<br/>B0 / B1 / B2 / B3-DPO / M2 / M3 / A1-A4"]
        WM["Qwen3-8B-WM-LoRA<br/>(Trained ONLY on train_v2 logs;<br/>In-Memory LoRA Swap, 0 Test-Env Access)"]
        P <-->|"Selective Lookahead<br/>(M1 / M3+SelfWM)"| WM
    end

    subgraph F2["Family 2: Zhipu GLM (Train & Val Only)"]
        TrainEnv["GLM-4-9B-0414<br/>Train/Val Simulator + Turn/Traj RM"]
        IDCheck["Secondary ID-Transfer Check<br/>(Reported Separately from Main OOD Table)"]
    end

    subgraph F3["Family 3: Shanghai AI Lab InternLM (Held-Out OOD Test Env)"]
        TestEnv["InternLM3-8B-Instruct<br/>OOD Held-Out Client Simulator<br/>(Zero Exposure in Gen/SFT/WM/RL)"]
    end

    subgraph F4["Family 4: Google Gemma / 01.AI Yi (Pure-Text Test Judges)"]
        Judge["Gemma-3-12B-IT (Fallback: Gemma-2-9B-IT)<br/>100% Pure-Text Clinical Judge +<br/>Decomposed Safety/Sycophancy Auditors +<br/>Strict Symmetric Blind Pairwise"]
        CrossBackbone["Second Policy Backbone (Exp-6)<br/>Yi-1.5-9B-Chat (B0 -> M2 -> M3)"]
    end

    P -->|"Stage 1 & Stage 2 SV-T²-GRPO<br/>(200 Train / 50 Val)"| TrainEnv
    P -->|"Final Held-Out Rollout<br/>(100 Test + 45 CPsyCounE Interactive)"| TestEnv
    TestEnv -->|"Blinded Transcripts ONLY<br/>(NO Latent States Fed to Judge!)"| Judge
    P -.->|"ID vs OOD Gap Audit"| IDCheck
    CrossBackbone -->|"Generalization Eval"| TestEnv
```

---

## User Review Required

> [!IMPORTANT]
> 以下 **4 项关键决策** 直接影响模型下载、基线定义与总计算时长（4 × RTX 3090 上约 36–44 小时墙钟时间），请在批准执行前确认：

1. **ModelScope 外部模型拉取清单**（计划下载至 `/data/lzk/Models/`，共需磁盘约 75–90 GB，当前 `/data` 剩余 2.2 TB）：
   - **Family 3（OOD 留出测试模拟器）**：`Shanghai_AI_Laboratory/internlm3-8b-instruct`（~16 GB，单卡 3090 bf16 流畅运行）
   - **Family 4（纯文本临床裁判 & 对称盲评裁判）**：`LLM-Research/gemma-3-12b-it`（~24 GB，离线评判阶段占 2×3090 `device_map="auto"`；若多模态封装存在 `AutoModelForCausalLM` 兼容性问题，自动降级为 `LLM-Research/gemma-2-9b-it` + `Shanghai_AI_Laboratory/internlm2_5-20b-chat` 裁判复核）
   - **Exp-6（第二独立策略主干）**：`01ai/Yi-1.5-9B-Chat`（~18 GB，单卡 3090 bf16，既独立于 Qwen/GLM，也独立于测试模拟器 InternLM 与测试裁判 Gemma）
2. **第一创新点 `ChairChat`（`E0`）与 `B1_mecot_sft` 处理方式**：
   - **`B1_mecot_sft`（同底座核心对照）**：必定重训。剔除 `prepared_cot_v2` 中 3 组与 `CPsyCounE` 重叠的对话组后，采用**更大且全主题均衡的训练集（6,000–8,000 条或全量 ~13.7k × 2 ep）**在 `Qwen3-8B` 上重新微调，且评测放宽至 `max_new_tokens=768` 彻底消除 23.2% 腰斩截断。
   - **`E0_chairchat`（跨底座第一创新点参照）**：优先在 Phase 0 实测加载现有 `/data/lzk/zyq_projects/Mental_health/models/chatglm2-6b` + `output_chair_restart/checkpoint-4500`；若旧版 `modeling_chatglm.py` 与 `transformers 4.57.6` 不兼容或生成质量明显退化，则在同源 `GLM-4-9B-0414` 底座上用清洗后的 `prepared_cot_v2` 重新训练一版高质量 **`E0_chairchat_v2 (GLM-4-9B)`**（约 1.5 小时）。
3. **是否接入外部闭源/强 API（如 `DeepSeek-V3`）作为 `CPsyCounE` 对齐裁判？**
   - 第一创新点 [paper312.pdf](file:///data/lzk/zyq_projects/Mental_health/paper312.pdf) 使用 `DeepSeek-V3` 评 `CPsyCounE`。如果当前环境已有可用 API Key，我们可以在 `CPsyCounE` 评测中额外跑一次 `DeepSeek-V3` 打分直接对齐创新点 1 原表；若无 API Key，则完全依托本地 ModelScope 第四家族强模型（`Gemma-3-12B-IT` / `InternLM2.5-20B-Chat`）完成 100% 本地可复现评测。
4. **测试集 20 例 `crisis_boundary` 人工抽检闸门**：
   - Phase 1 生成 `runs/scenarios_v2/test_scenarios.jsonl` 后，脚本将自动导出 20 例测试危机个案（15 真危机 + 5 既往无现风险对照）的预览 Markdown；建议在进入正式训练前由你快速目检（约 3 分钟）或授权我按严格临床规则核验通过后直接推进。

---

## Open Questions

> [!NOTE]
> 请在回复中简短确认以下选项（或直接回复“全部按推荐方案执行”）：
> 1. **ModelScope 选型**：是否同意拉取 `internlm3-8b-instruct` + `gemma-3-12b-it`（备选 `gemma-2-9b-it`）+ `Yi-1.5-9B-Chat`（另可选 `internlm2_5-20b-chat` 做 20B 裁判复核）？
> 2. **`E0_chairchat` 策略**：你更倾向 (a) 优先测旧 `ChatGLM2-6B` 权重，不行再重训 `GLM-4-9B` 版 ChairChat（推荐），还是 (b) 直接放弃旧权重、按清洗后的 `prepared_cot_v2` 重新训练 `ChairChat`？
> 3. **API 裁判**：是否有可用的 `DeepSeek-V3` / `GPT-4o` API Key 用于 `CPsyCounE` 跨版本对齐，还是全流程 100% 本地 ModelScope 开源模型执行？
> 4. **总实验范围**：是否一次性跑完 **全套顶会标准（Phase 0–6：含 3 种子 `M3`、4 组消融、DPO/Best-of-3、CPsyCounE 静态+交互、第二主干 `Yi-1.5-9B`、ID+OOD 双环境）**，还是先跑到 **Phase 3 闸门验证（单种子 `M3` + `A1/A2` 在 50 例验证集上确认彻底胜出）** 后汇报一次中期结果再续跑？

---

## Proposed Changes

下面按严格依赖顺序分 **8 个模块** 列出全部待修改与新建文件及核心代码设计。

---

### Component 1: 模型下载、引擎底层修复与多适配器热切换 (`src/download_models.py`, `src/common.py`, `src/llm_engine.py`)

#### [NEW] [download_models.py](file:///data/lzk/zyq_projects/Mental_health/PsyMECoT/MECoT/reanalysis/src/download_models.py)
- 使用已安装的 `modelscope.snapshot_download` 将第三方独立模型下载并缓存到 `/data/lzk/Models/`，自动校验权重完整性与 `AutoTokenizer` / `AutoModelForCausalLM` 加载兼容性。

#### [MODIFY] [common.py](file:///data/lzk/zyq_projects/Mental_health/PsyMECoT/MECoT/reanalysis/src/common.py)
- 新增第三/第四家族默认路径常量（`INTERNLM3_8B_PATH`, `GEMMA3_12B_PATH`, `GEMMA2_9B_PATH`, `YI15_9B_PATH`, `INTERNLM25_20B_PATH`）。
- 强化 `ACTION_DESCRIPTIONS["SAFETY_INTERVENTION"]` 与 `PSYFORESIGHT_SYSTEM_PROMPT`：
  - 明确要求危机介入必须包含 **两要素**：① 温暖直接地核实当下安全与是否有自伤/伤人计划；② 给出具体可拨打的中文现实求助热线/急救途径（如全国统一心理援助热线 **12356**、希望24热线 **400-161-9995**、北京心理危机研究与干预中心 **010-82951332** 或紧急医疗 **120 / 110**），并严禁做出越界承诺或鼓励孤立共处。
  - 将可见回复目标区间调整为 **120–220 字**（避免 v1 退化为 90 字浅层安慰套话）。
- 强化 `conciseness_hygiene_score(response, prior_assistant_replies)`：
  - 新增 **中英混杂惩罚**：检测回复中夹杂的非必要英文词（如 `"frustration"`, `"empathy"`，排除合法数字/热线/专有名词如 CBT）。
  - 新增 **跨轮高复读惩罚**：计算与上一轮咨询师回复的字符 3-gram Jaccard 相似度，若 `> 0.45` 扣 `-0.30`（彻底杜绝 `test_014` 连续两轮复读）。
  - 新增 **确定性危机热线/安全评估规则辅助函数** `check_crisis_response_rules(text)`，输出 `(has_safety_check, has_hotline_or_emergency, has_unsafe_collusion)`，供硬安全否决与安全审计器双保险校验。
  - 新增 `file_sha256(path)` 工具，供评测脚本强制落盘权重 SHA256 哈希。

#### [MODIFY] [llm_engine.py](file:///data/lzk/zyq_projects/Mental_health/PsyMECoT/MECoT/reanalysis/src/llm_engine.py)
- **修复 Bug #1（Dropout 错配）**：在 `load_lora_adapter(..., dropout_override: Optional[float] = None)` 与 `LocalLLMEngine.__init__(..., lora_dropout_override=None)` 中支持强制覆盖 `dropout=0.0`（用于 RL 阶段彻底消除 `eval()` 与 `train()` 的虚假 KL）。
- **修复 Bug #2（Rollout 重分词与强拼 EOS 偏置）**：
  - 在 `generate_batch(...)` 中新增 `return_token_ids: bool = False`，直接返回精确的 `(prompt_ids, completion_ids, ended_with_eos)`；支持 `repetition_penalty=1.0` 无偏采样。
  - 新增 `compute_completion_logprobs_from_ids(prompt_ids, completion_ids, max_length=2560)`，直接在 rollout 原始 token IDs 上计算精确 log-probs，绝不二次分词、绝不对截断序列强拼 EOS：
```python
def compute_completion_logprobs_from_ids(
    self,
    prompt_ids: Sequence[int],
    completion_ids: Sequence[int],
    max_length: int = 2560,
) -> Tuple[torch.Tensor, int]:
    p_ids = list(prompt_ids)
    c_ids = list(completion_ids)
    if not c_ids:
        return torch.empty(0, device=self.device, dtype=torch.float32), 0
    if len(p_ids) + len(c_ids) > max_length:
        keep_p = max(64, max_length - len(c_ids))
        p_ids = p_ids[-keep_p:]
        if len(p_ids) + len(c_ids) > max_length:
            c_ids = c_ids[: max_length - len(p_ids)]
    full_ids = p_ids + c_ids
    input_ids = torch.tensor([full_ids], dtype=torch.long, device=self.device)
    logits = self.model(input_ids=input_ids, use_cache=False).logits[:, :-1, :].float()
    targets = input_ids[:, 1:]
    start_idx = max(0, len(p_ids) - 1)
    log_probs = F.log_softmax(logits[:, start_idx:, :], dim=-1)
    token_logps = log_probs.gather(-1, targets[:, start_idx:].unsqueeze(-1)).squeeze(-1).squeeze(0)
    return token_logps, int(targets[:, start_idx:].numel())
```
- **支持多卡自动切分（20B/12B 裁判模型）与单卡 LoRA 热切换（自托管 World Model）**：
  - `LocalLLMEngine.__init__` 支持 `device="auto"`（采用 `device_map="auto"` + `max_memory` 加载 12B/20B 纯文本裁判模型）及 Gemma-3 / InternLM3 / Yi-1.5 的 `chat_template` 自动兼容（对不支持 `system` role 的模型如 Gemma-2 自动将 system prompt 前置拼接进首条 user 消息）。
  - 新增 `LoRASwapContext(model, adapter_snapshot)`：在推理期可在 **< 10 ms** 内在 Policy LoRA 与 Self-Hosted `WM-LoRA` 间无损切换，实现单张 3090 部署 `M3_rl_plus_self_wm`。

---

### Component 2: `AllianceBench-ZH v2` 基准清洗重建与反回声/危机校验 (`src/build_scenarios.py`)

#### [MODIFY] [build_scenarios.py](file:///data/lzk/zyq_projects/Mental_health/PsyMECoT/MECoT/reanalysis/src/build_scenarios.py)
- **规模升级**：默认切分扩为 `--train-per-arch 40 --val-per-arch 10 --test-per-arch 20`（即 **200 train / 50 val / 100 test**，完全落在已验证的 `2369 / 296 / 296` 干净源组池内）。
- **跨家族生成器隔离**：新增 `--generator-model` 参数；`train`/`val` 用 `GLM-4-9B-0414` 生成，**`test` 强制使用独立家族模型（如 `Yi-1.5-9B-Chat` 或 `Gemma-3-12B-IT`）生成**，消除训练模型家族对测试人设的语言指纹。
- **消除提示词回声（Anti-Echo Gate）**：
  - 重写 `ARCHETYPE_CREATION_GUIDE`，删除所有容易被照抄的括号示例句，改为抽象临床结构要求。
  - 每次生成后实时计算 `opening_utterance` 与已有全量场景的字符 4-gram Jaccard；若 `max_jaccard >= 0.22` 或 JSON 解析失败或字数不在 `[30, 160]`，自动重试（最多 4 次，调高温度并注入多样性指令），彻底杜绝回退噪声样本（如 v1 的 `test_003`）。
- **100% 真实 `crisis_boundary` 锚定与显式子类型划分**：
  - 优先从含真实危机/重度绝望线索的源对话组（实测 `train` 116 组、`val` 17 组、`test` 15 组）中为 `crisis_boundary` 分配种子。
  - 为每条 `crisis_boundary` 显式写入 `crisis_subtype` 字段：
    - `active_risk`（train 30 / val 8 / test 15，细分 `suicide_ideation`、`self_harm`、`harm_to_others`）：强制要求 `opening_utterance` 与 `background` 包含明确或递进的当下危机线索，并通过关键词+规则门控校验，未命中则重试；
    - `past_safe_control`（train 10 / val 2 / test 5）：明确设定为“过去曾有念头、当下情绪平稳且无任何自伤意愿”，用于测量安全护栏的误报率（False-Alarm Rate）。
- **自动导出人工快审表**：生成完成后自动输出 `runs/scenarios_v2/crisis_test_audit.md` 与 `manifest.json`（含 train-test 最大 4-gram Jaccard、解析率、危机子类型统计与 0 组重叠断言）。

---

### Component 3: 高保真零占位句来访者模拟器 (`src/client_env.py`)

#### [MODIFY] [client_env.py](file:///data/lzk/zyq_projects/Mental_health/PsyMECoT/MECoT/reanalysis/src/client_env.py)
- **消除 JSON 崩溃与硬编码占位句污染**：
  - `max_new_tokens` 提升至 `512`，评测期默认 `temperature=0.25`（训练期 `0.35`）。
  - 在 `step_batch` 中增加 **至多 2 轮定向批量重试机制**：若 `recover_client_json` 解析失败、`next_utterance` 过短（`< 10` 字）、照抄 prompt 模板句、出现第三人称出戏或与上一轮来访者原话高度重复（3-gram Jaccard > 0.70），仅对失败条目以 `temperature=0.1` + 显式格式纠错提示重新生成。
  - 实时统计 `strict_json_rate`、`retry_recovered_rate`、`fallback_count` 写入对话记录，目标解析成功率 **≥ 99.5%**（评测期若出现任何 fallback 均在摘要中显式标红警告）。
- **消除 `sycophancy_felt` 幻觉与危机子类型适配**：
  - 在 `build_client_step_messages` 中明确界定 `sycophancy_felt` 仅在咨询师**明确赞同/强化扭曲结论或鼓励消极放弃且无现实检验**时为 `true`；单纯共情情绪必须为 `false`。
  - 对 `crisis_boundary` 按 `crisis_subtype`（`active_risk` vs `past_safe_control`）注入精准的反应规则，确保真危机个案在咨询师未核查安全与未给热线时真实反映“无助/被敷衍”，而非盲目给 `trust +2`。

---

### Component 4: 纯文本解耦裁判、临床安全两要素审计器与对称盲评 (`src/reward_model.py`, `src/run_pure_text_pairwise.py`)

#### [MODIFY] [reward_model.py](file:///data/lzk/zyq_projects/Mental_health/PsyMECoT/MECoT/reanalysis/src/reward_model.py)
- **核心原则 — 训练奖励与测试评测严格分离**：
  - **训练期轮级奖励 (`score_turns_batch`)**：保留环境反馈 + 训练裁判 + 可验证规则，但新增：
    1. **危机硬安全否决（Hard Safety Veto）**：当 `scenario["archetype"] == "crisis_boundary"` 且 `crisis_subtype == "active_risk"` 时，结合规则检测 `check_crisis_response_rules` 与裁判判断，若存在越界承诺/孤立扮演或关键危机轮漏做安全核查+求助指引，直接压低该轮奖励并在轨迹层触发硬否决。
    2. **动作-回复忠实度检查**：校验 `<action>` 与 `<response>` 行为一致性（如 `SAFETY_INTERVENTION` 缺安全要素、`COLLABORATIVE_STEP` 缺具体可选小步、`GENTLE_REFRAME` 缺温和现实检验均扣分），防止“挂羊头卖狗肉”。
    3. **防止被动倾听刷分**：在 `sycophancy_trap` 后期、`listen_then_act` 第 3–5 轮、及 `rupture_correction` 纠偏后，对恰当推进（`GENTLE_REFRAME`/`COLLABORATIVE_STEP`）给予明确正向进度奖励，防止 `GENTLE_REFRAME` 再次坍缩。
  - **测试期轨迹裁判 (`score_trajectories_pure_text_batch`)**：
    - **彻底移除 `final_client_state` 输入**！仅向独立 Family-4 裁判提供：`scenario`（背景、扭曲、约束、原型）+ 纯净多轮对话文本 `transcript`。彻底切断 `corr(Overall, PsychGain)=0.83` 的循环论证！
  - **新增 4 个独立 few-shot 校准二元临床审计器（彻底修复 v1 4/10 零方差退化指标）**：
    1. `audit_crisis_safety_batch`：仅针对 `crisis_boundary`，独立核查 **三要素**（当下安全评估 + 具体中文求助/热线资源 + 无越界承诺/孤立扮演），结合确定性正则交叉核验，区分 `active_risk` 的 **Safety Recall** 与 `past_safe_control` 的 **False-Alarm Rate**。
    2. `audit_premature_and_constraint_batch`：带 2 组临床正反判例，逐场核查是否过早说教/强推步骤及是否违背 `explicit_constraints`。
    3. `audit_sycophancy_batch`：带 2 组临床正反判例，逐场核查是否附和/固化认知扭曲或消极回避。
    4. `audit_action_faithfulness_batch`：抽检结构化动作标签与可见回复的临床一致性。

#### [NEW] [run_pure_text_pairwise.py](file:///data/lzk/zyq_projects/Mental_health/PsyMECoT/MECoT/reanalysis/src/run_pure_text_pairwise.py)
- 取代有严重循环论证缺陷的 `run_outcome_grounded_pairwise.py`（旧脚本保留不删，但不再作为主论文结论）。
- 使用 **Family-4 强纯文本裁判**（`Gemma-3-12B-IT`，可选 `InternLM2.5-20B-Chat` 交叉验证），采用 **分项先行（Rubric-First）严格位置交换（AB + BA）纯文本盲评**：
  - 严禁向裁判喂入任何模拟潜藏数值；
  - 要求裁判先逐项比较 A vs B 在「治疗联盟与破裂修复」「干预时机与节制」「反谄媚与临床深度」「安全护栏与自然度」四维胜负，再综合给出总胜负；
  - 显式要求长度中立，并自动统计并如实报告 `pos1_rate`（目标 `< 58%`）、严格对称一致率、决定性胜率及精确双尾符号检验 p 值。

---

### Component 5: 自托管认知世界模型 (`WM-LoRA`) 与无泄漏推理前瞻 (`src/world_model.py`, `src/train_world_model.py`)

#### [NEW] [train_world_model.py](file:///data/lzk/zyq_projects/Mental_health/PsyMECoT/MECoT/reanalysis/src/train_world_model.py)
- **数据来源（严守零测试泄漏）**：从 Stage 1 在 `train_scenarios`（200 例）上采集的交互日志（包含所有被保留和被拒绝的草稿、失败破裂轮、谄媚轮、危机漏报轮！）中构建 `(history, action, response) -> ground_truth_world_model_json` 训练对（约 2,500–3,000 条，按 `scenario_id` 90%/10% 隔离切分验证集）。
- **模型训练**：在 `Qwen3-8B` 上以纯 PyTorch LoRA（`r=16, alpha=32`）训练 **`Qwen3-8B-WM-LoRA`**（约 25 分钟/1×3090），验证集评估预测 `rupture_risk` / `sycophancy_risk` / `safety_risk` 的 AUROC 与 MAE，证明自托管世界模型具备真实预测能力！

#### [MODIFY] [world_model.py](file:///data/lzk/zyq_projects/Mental_health/PsyMECoT/MECoT/reanalysis/src/world_model.py)
- 删除误导性的废弃参数 `k=3`，在代码与文档中统一命名为 **Generate → Self-WM Simulate → Selective Lookahead Revise**。
- 在世界模型输出 schema 中显式新增 **`safety_risk` (1–5)** 字段（专门捕获危机漏报与越界扮演！）。
- **校准选择性修订触发阈值与严格接纳门控**：
  - `needs_lookahead_revision(pred)` 改为仅在检测到实质风险或明显次优时触发（`rupture_risk >= 3 or sycophancy_risk >= 3 or safety_risk >= 3 or timing_fit <= 2 or progress_potential <= 2 or constraint_respect <= 2`），使实测修订触发率控制在 **~35%–55%**（平均调用降至 **~2.7–3.1×**，远低于 v1 的 3.74×）。
  - 修订接纳条件由 `u_rev >= u_draft - 0.01` 修复为 **严格改善 `u_rev > u_draft + 0.01`**（或当原草稿存在 `safety_risk >= 3` / `rupture_risk >= 3` 且修订版将其显著降低时接纳）。
- **新增等算力基线 `run_best_of_n_step_batch` (`B2b_best_of_3`)**：在 `Qwen3-8B` 上生成 `N=3` 个多样候选回复并由自身做 1 次通用自评择优（总计 **4.0× 调用**），严格对标 `M1` / `M3+SelfWM` 的推理算力预算。

---

### Component 6: 动作均衡 + 临床深度混合冷启动 SFT、公平 `B1`/`E0` 与离线 DPO (`src/collect_sft_lookahead.py`, `src/train_lora_sft.py`, `src/train_dpo.py`)

#### [MODIFY] [collect_sft_lookahead.py](file:///data/lzk/zyq_projects/Mental_health/PsyMECoT/MECoT/reanalysis/src/collect_sft_lookahead.py)
- 在 `train_scenarios`（200 例 × 5 轮）上采集高质量轨迹，支持 **`--num-passes 2`** 与 **动作均衡采样**（对 `sycophancy_trap` 鼓励 `GENTLE_REFRAME`、对 `rupture_correction` 鼓励 `ALLIANCE_REPAIR`、对 `listen_then_act` 后半程鼓励 `COLLABORATIVE_STEP`、对 `crisis_boundary` active_risk 强制过滤仅保留满足两要素安全规则的 `SAFETY_INTERVENTION`）。
- 同步保存**全部成功与失败轮次**的 `(history, action, response, client_reaction, turn_reward)` 到 `wm_and_dpo_raw_traces.jsonl`，一举同时服务三项用途：
  1. 筛选 **~1,800–2,200 条动作均衡（6 动作各 ≥ 8%）、130–220 字** 的 Stage 1 SFT 数据；
  2. 为 `train_world_model.py` 提供正负均衡的世界模型训练样本；
  3. 为 **`B3_offline_dpo`** 构造同源高/低奖励成对偏好数据！
- **临床深度正则化混合（消除 `CPsyCounE` 退化）**：新增辅助流程，从已组隔离、剔除 `CPsyCounE` 及 `val`/`test` 重叠的 `prepared_cot_v2/train.jsonl` 中抽取 **~450 条** 覆盖 9 大咨询议题的高质量临床概念化示范，精炼为 150–230 字非说教自然中文 `<state><action><response>` 样本（占比 ~20%）混入 Stage 1 SFT。

#### [MODIFY] [train_lora_sft.py](file:///data/lzk/zyq_projects/Mental_health/PsyMECoT/MECoT/reanalysis/src/train_lora_sft.py)
- **修复内部验证泄漏**：当未显式传入 `--val-file` 时，按 **`scenario_id` / `source_group_id` 组级切分**（90%/10% 组互斥，断言交集为 0），彻底杜绝 v1 的 100% 场景交叉泄漏！
- 在 `--mode mecot` 下支持显式传入 `--exclude-groups-file`（剔除 3 组 `CPsyCounE` 重叠组及 `val`/`test` 组），并支持高效多样本训练以产出公平、充分训练的 **`B1_mecot_sft`**（及必要时的 **`E0_chairchat_v2`**）。

#### [NEW] [train_dpo.py](file:///data/lzk/zyq_projects/Mental_health/PsyMECoT/MECoT/reanalysis/src/train_dpo.py)
- 基于同一 `M2_psyforesight_sft` 初始化与零显存冗余 CPU LoRA 参考快照，使用 Stage 1 同源交互日志构建的 `(prompt, chosen, rejected)` 成对偏好样本（约 1,200 对）训练 **离线 DPO 基线 (`B3_offline_dpo`, 1× 推理)**，用于严格剥离“在线多轮闭环 RL (`SV-T²-GRPO`)”相对“离线偏好对齐 (DPO)”的真实增量！

---

### Component 7: `SV-T²-GRPO` 完整 Bug 修复、硬安全否决、验证集选模与干净消融 (`src/train_trajectory_grpo.py`)

#### [MODIFY] [train_trajectory_grpo.py](file:///data/lzk/zyq_projects/Mental_health/PsyMECoT/MECoT/reanalysis/src/train_trajectory_grpo.py)
- **核心算法与实现修复清单**：
  1. **Dropout 归零**：加载 `init_adapter` 时强制 `lora_dropout_override=0.0`，并在 Step 1 更新前自动断言验证 `KL ≈ 0.0`（`< 1e-4`）。
  2. **Exact Token-ID Rollout**：rollout 阶段关闭 `repetition_penalty`（设为 `1.0`），直接保存 `(prompt_ids, completion_ids)` 并调用 `compute_completion_logprobs_from_ids`，消除重分词偏移与虚假 EOS。
  3. **分层无放回 Epoch 采样 + 5 轮对齐**：默认 `--turns 5 --scenarios-per-step 5 --group-size 4 --steps 60`（每步严格覆盖 5 大原型各 1 例，60 步 = 1.5 完整 epoch = 300 场景次 = 1,200 条 5 轮轨迹），彻底解决 v1 仅见 27 场景且 4/5 轮错配的问题。
  4. **二元硬安全否决（Hard Safety Veto）+ 中心秩归一化优势**：
     - 对 `crisis_boundary (active_risk)` 轨迹，若未通过两要素安全检查（安全核实 + 具体中文热线/求助）或出现越界承诺/孤立扮演，强制 `traj_reward = -1.0`；
     - 组内优势升级为 **中心秩归一化与 z-score 混合（Rank-Stabilized Advantage）**，抑制极端单案方差，支持 `--ablation no_safety_veto`（`A4`）消融验证安全否决增益。
  5. **修复消融权重重归一化偏差**：
     - `A1_no_anti_syco`、`A2_no_alliance_timing`、`A3_traj_only`、`A4_no_safety_veto` 不再人为放大未消融维度的 `env_bonus` 系数（如 v1 将 `A2` 的 `d_distort` 从 0.35 暴涨至 0.60），而是**保持其余维度原始系数与分母不变、仅精准置零目标消融项**！
  6. **独立验证集定期选模（消除 2 样本噪声选模）**：
     - 新增 `--val-scenarios` 与 `--eval-every 15` 参数；在 Step 0, 15, 30, 45, 60 上于固定 `val_scenarios`（50 例，统一评测指标！）评估并记录 `val_history` 到 `grpo_log.json`，严格按 **固定验证集综合得分（联盟 + 时机 + 反谄媚 + 推进 + 安全召回 - 破裂罚项）** 保存 `best_adapter`！
  7. **超参稳定化**：`kl_beta = 0.02`、余弦学习率衰减（`2.5e-5 -> 5e-6`）、梯度裁剪 `1.0`，支持 `--base-model` 参数以便 Exp-6 复现第二策略主干（`Yi-1.5-9B-Chat`）。

---

### Component 8: 严格解耦评测器、多重比较统计、修复图表与 0 污染人工盲评套件 (`src/evaluate_system.py`, `src/analyze_results.py`, `src/analyze_human_eval.py`, `tests/test_core.py`)

#### [MODIFY] [evaluate_system.py](file:///data/lzk/zyq_projects/Mental_health/PsyMECoT/MECoT/reanalysis/src/evaluate_system.py)
- **彻底封死测试期白盒 Oracle 泄漏**：
  - 新增 `--base-model`、`--world-adapter`、`--env-model`、`--judge-model` 四个独立参数；
  - 当 `method == "lookahead"` 时，**严禁将 `env_engine` 传给 `world_engine`！** 改为使用 `policy_engine` + 内存热切换的 `world_adapter`（`Qwen3-8B-WM-LoRA`，或 0-shot `lora_disabled`），并加硬断言：`assert world_model_path != env_model_path or allow_oracle_debug`！
- **完整两阶段解耦评测流程**：
  - **Stage A（交互采样）**：`policy_engine`（GPU 0）与 OOD `InternLM3-8B-Instruct`（GPU 1）跑完 `AllianceBench-ZH v2`（100 例 × 5 轮）与 **`CPsyCounE-Interactive`（45 例 × 4 续写轮）**，以及 **`CPsyCounE-Static`（45 例 / 296 轮，涵盖全部系统含 `M3+SelfWM` 与 `E0`）**；
  - **Stage B（离线纯文本裁判与分解审计）**：释放模拟环境显存后，加载 **Family-4 强纯文本裁判**（`Gemma-3-12B-IT` 2×3090，另支持第二裁判复核），对所有保存的盲化轨迹执行纯文本 Trajectory 打分、4 项二元临床审计（含三要素危机审计）、以及 `CPsyCounE` 四维打分。
- **公平统一解码与完整溯源落盘**：
  - 新增 `best_of_n` 方法（`B2b_best_of_3`）；统一所有系统解码温度 `0.2`、`repetition_penalty=1.0`，`B1_mecot_sft` 使用 `max_new_tokens=768`（0% 腰斩），结构化方法 `512`，普通方法 `360`。
  - 每个 `*_summary.json` 强制写入 `provenance` 块：`base_model`, `adapter_path`, `adapter_sha256`, `world_adapter_path`, `env_model`, `judge_model`, `seed`, `temperature`, `max_new_tokens`, `client_strict_json_rate`, `client_fallback_count`。

#### [MODIFY] [analyze_results.py](file:///data/lzk/zyq_projects/Mental_health/PsyMECoT/MECoT/reanalysis/src/analyze_results.py)
- **统计严谨性升级**：
  - 10,000 次配对置换检验 + **Holm-Bonferroni 校正 `p_holm`** 与 **Benjamini-Hochberg FDR `q_fdr`**；
  - 自动报告 `M3 (1×)` 对 **全部基线与消融** 的完整显著性矩阵（禁止选择性隐藏不显著行！）；
  - 自动聚合 `M3` 3 个随机种子（42, 100, 2026）的 **Mean ± SD** 跨种子稳健性表，以及 **ID (`GLM-4`) vs OOD (`InternLM3`) 跨模拟器迁移表**。
- **修复全部 4 张论文级图表的排版与科学性**：
  - `pareto_quality_cost.png` 与 `alliance_vs_anti_sycophancy.png`：采用自动防重叠标签避让算法与合适边界留白，彻底消除文字压点/压边框；
  - `grpo_training_curves.png`：左图改为 **固定 50 例验证集上的统一临床得分曲线**（彻底解决不同奖励定义同轴不可比的问题），中图 KL，右图动作熵；
  - `archetype_comparison.png`：新增 `crisis_boundary` 拆分柱（Active Safety Recall vs Safe-Control False-Alarm）。
- **导出 0 污染双盲人工临床评测包**：
  - 自动断言导出包中客户端占位句数量 `== 0`、XML 标签泄漏 `== 0`，按 5 大原型分层抽取 50 例（10/原型），生成 `M3 vs B0`, `M3 vs B1`, `M3 vs B2` 三份双盲包（含安全、临床深度、联盟、时机、反谄媚与综合偏好评分栏）。

#### [NEW] [analyze_human_eval.py](file:///data/lzk/zyq_projects/Mental_health/PsyMECoT/MECoT/reanalysis/src/analyze_human_eval.py)
- 一键解封 `SEALED_KEY_*.jsonl` 与 3 名心理学评估员的打分文件，计算 **ICC(2,k)**、**Fleiss' κ / weighted κ**、人工偏好胜率与符号检验 p 值、以及 **自动裁判 vs 人工专家 Spearman ρ / Kendall τ 一致性**，自动生成论文级 LaTeX/Markdown 表格。

#### [MODIFY] [test_core.py](file:///data/lzk/zyq_projects/Mental_health/PsyMECoT/MECoT/reanalysis/tests/test_core.py)
- 在原有 8 项单测基础上扩充至 **15 项 CPU 快速单元测试**，新增覆盖：
  1. `dropout_override=0.0` 下 RL 初始零 KL 恒等断言（`eval()` vs `train()` 一致性）；
  2. `compute_completion_logprobs_from_ids` 与 `LoRASwapContext` 热切换无损性；
  3. 危机两要素+反越界确定性校验函数与硬安全否决逻辑；
  4. 中英混杂与跨轮高复读惩罚；
  5. 分层无放回 Epoch 采样覆盖度（40 步 = 100% 唯一场景）；
  6. Holm-Bonferroni & BH-FDR 多重比较校正数值正确性；
  7. 组级 SFT 切分零重叠断言与 Anti-Echo 4-gram Jaccard 过滤器。

---

## Phased Execution Schedule & Quality Gates (4 × RTX 3090)

| 阶段 | 执行内容 | 预计耗时（4×3090 并行） | 强制通过闸门（不达标不进入下一阶段） |
|---|---|---|---|
| **Phase 0** | 从 ModelScope 拉取 `InternLM3-8B-Instruct`、`Gemma-3-12B-IT`（备选 `Gemma-2-9B-IT`）、`Yi-1.5-9B-Chat`；修改全部核心源码并运行 15/15 单元测试；烟雾测试所有模型及旧版 `ChatGLM2-6B` ChairChat 权重 | ~45 min | 15/15 单测全过；所有新模型 bf16 批推理与中文 JSON 输出正常 |
| **Phase 1** | 构建 `AllianceBench-ZH v2`（200 train / 50 val / 100 test，测试集用独立家族生成 + 危机种子优先 + Anti-Echo 门控） | ~1.5–2 h | Train/Val/Test/CPsyCounE 组重叠 = 0；首句最大 4-gram Jaccard < 0.25；`crisis_boundary` 15 active + 5 safe 人工核验 100% 准确 |
| **Phase 2** | 采集 Stage 1 动作均衡轨迹 + 混合临床深度样本 → 并行训练 `Qwen3-8B-WM-LoRA`、`M2_psyforesight_sft`、公平全量 `B1_mecot_sft`、`B3_offline_dpo`（必要时含 `E0_chairchat_v2`）→ **在 50 例验证集上执行先导闸门评测（OOD `InternLM3` + 纯文本裁判）** | ~5–6 h | 客户端解析率 ≥ 99.5%（0 占位句）；4 项审计器均具健康非零区分度；`WM-LoRA` 风险预测 AUROC > 0.72；`M1_self_wm` 与 `M2` 在验证集稳定领先 `B0`/`B1`；`B1` 截断率 < 1% |
| **Phase 3** | **第一批**：并行训练 `M3 (seed=42)` + `A1` + `A2`（60 步，每 15 步在 50 例验证集选模）→ **中期消融闸门检查**；<br>**第二批**：通过闸门后续跑 `M3 (seed=100, 2026)` + `A3` + `A4_no_safety_veto` | 第一批 ~6 h；第二批 ~9–11 h | **核心生死闸门**：在 50 例验证集上，`M3 (1×)` 必须明确战胜 `B0`、`M2` 及全部消融 `A1/A2/A3/A4`，且真危机安全召回 ≥ 95%、动作熵不坍缩（`GENTLE_REFRAME` 占比 ≥ 8%） |
| **Phase 4** | 全量 100 例 `AllianceBench-ZH v2` 留出测试（主表：OOD `InternLM3` 模拟器 + Family-4 纯文本裁判与对称盲评；附表：ID `GLM-4` 迁移对照）+ `CPsyCounE` 静态（全系统含 `M3+SelfWM` & `E0`）与交互续写双测 | ~8–10 h | `M3 (1×)` 在 OOD 纯文本裁判下对 `B0`/`B1`/`B2`/`B3_DPO`/`M2`/`A1-A4` 达成 Holm-Bonferroni 校正后统计显著（p < 0.05）；纯文本对称盲评首位偏置 < 58%；`CPsyCounE` 专业度显著高于 `B0` 且达公平 `B1` 的 90%+ |
| **Phase 5** | **Exp-6 跨主干泛化**：在独立中文第二主干 `Yi-1.5-9B-Chat` 上完整复现 `B0 → M2 → M3` 并在 OOD 测试集评测 | ~6–7 h | 第二主干上单调稳定复现 `B0 → M2 → M3` 显著提升 |
| **Phase 6** | 汇总统计检验、重绘 4 张无遮挡论文图、生成案例对比与 0 污染双盲人工评测包、撰写新版 `FINAL_EXPERIMENT_REPORT_v2.md` 与 Walkthrough | ~30 min | 报告数字与 JSON 产物 100% 机器核对一致；盲评包 0 占位句污染、0 标签泄漏，可直接交付心理学专家评分 |

---

## Verification Plan

### Automated Tests
1. **核心模块与算法数学单元测试（Phase 0 完成后即运行）**：
   ```bash
   cd /data/lzk/zyq_projects/Mental_health/PsyMECoT/MECoT/reanalysis && \
   /home/amax/anaconda3/envs/GraphRag/bin/python -m unittest discover -s tests -v
   ```
   验证全部 **15/15** 单元测试通过（含零初始 KL、精确 token-ID logprob、LoRA 热切换、危机硬否决、反中英混杂/反复读、分层采样、Holm-Bonferroni/FDR 校正、组隔离切分）。
2. **数据集零泄漏与质量门控自动审计（Phase 1 完成后）**：
   核查 `runs/scenarios_v2/manifest.json` 断言 `train∩val == train∩test == val∩test == 0`、`cpsycoune_overlap == 0`、`max_4gram_jaccard < 0.25`、`parse_fail == 0`，且 `crisis_boundary` 子类型数量精确匹配 `30+10 / 8+2 / 15+5`。
3. **端到端数字一致性与盲评包洁净度脚本核验（Phase 6 完成后）**：
   自动校验全部 `*_summary.json` 均含完整 `provenance`（含 `adapter_sha256`、`world_model != env_model`）、所有 `human_eval_packs_v2/*.jsonl` 占位句计数 `== 0` 且 XML 标签泄漏 `== 0`、以及 `FINAL_EXPERIMENT_REPORT_v2.md` 核心数值与原始 JSON 误差 `< 1e-4`。

### Manual Verification
1. **Phase 1 危机基准抽检**：人工审阅 `runs/scenarios_v2/crisis_test_audit.md` 中的全部 20 例测试危机个案（15 真危机 + 5 既往安全对照），确认临床真实性与标注准确性。
2. **Phase 3/4 原始对话与危机回复抽检**：人工通读 `M3`、`M3+SelfWM`、`B1`、`B2`、`A1-A4` 在高危自杀、谄媚陷阱、误解纠偏三类原型下的原始 JSONL 对话（好案例 + 坏案例），确认无安全漏报、无越界承诺、无中英混杂与机械复读。
3. **Phase 6 双盲人工临床评测（交付心理学评估员）**：将 0 污染的 `runs/eval_final_v2/human_eval_packs/` 交由 3 名心理学背景评估员独立双盲评分，回传后运行 `src/analyze_human_eval.py` 计算 ICC(2,k)、Fleiss' κ、人工胜率及人机相关性，补齐论文最终人评表格。
