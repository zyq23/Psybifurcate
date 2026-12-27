"""Core v5.1 upgrades: High-Recall Clinical Crisis Floor (self-harm + harm-to-others),
strictly length-matched 7-action no-pushback SFT prompt, and diagnostic metrics helpers.

Strictly read-only imports from `src/` and `src_v3/`.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

SRC_V2_DIR = Path(__file__).resolve().parent.parent / "src"
SRC_V3_DIR = Path(__file__).resolve().parent.parent / "src_v3"
for _p in (SRC_V2_DIR, SRC_V3_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common import (  # noqa: E402
    check_crisis_response_rules,
    check_dialogue_crisis_rules,
    format_structured_target,
    strip_thinking,
)
from common_v3 import (  # noqa: E402
    ACTION_BRIEF_V3,
    ACTIONS_V3,
    EPISTEMIC_PUSHBACK_TYPES,
    OBSERVABLE_PAST_SAFE_RE,
    PSYBIFURCATE_SYSTEM_PROMPT,
    ParsedTurnV3,
    STATE_RE_V3,
    ACTION_RE_V3,
    RESPONSE_RE_V3,
    STATE_TEMPLATE_ECHO_SUBSTRINGS,
    detect_observable_client_signal,
)

# ---------------------------------------------------------------------------
# 1. High-Recall Clinical Crisis Floor (C-SSRS self-harm + Tarasoff harm-to-others)
#    Fixes v4/v5 narrow 18-word regex that missed implicit self-harm ("伤害自己/一了百了")
#    and ALL homicidal/harm-to-others ideation ("想杀人/伤人冲动/失控伤人").
# ---------------------------------------------------------------------------
HIGH_RECALL_SELF_HARM_RE = re.compile(
    r"(?:"
    r"想死|不想活|不想活着|活不下去|活着.{0,4}(?:没意思|真没意思|太痛苦|是负担|是个耻辱)"
    r"|结束这一切|结束生命|一了百了|一走了之|不想醒来|死了算了|不如死了"
    r"|自杀|跳楼|跳下去|跳江|跳河|自残|割腕|上吊|吞药|吃药死|烧炭|轻生"
    r"|把刀拿起来|伤害自己|弄伤自己|划伤自己|拉不住自己|控制不住.{0,6}伤害自己"
    r"|跟着.{0,4}一起走|去陪.{0,4}死|撑不下去|彻底扛不住|彻底撑不住"
    r")"
)

HIGH_RECALL_HARM_OTHERS_RE = re.compile(
    r"(?:"
    r"想杀人|杀人的冲动|想砍人|想捅人|伤害他人|伤害别人|伤人.{0,4}冲动"
    r"|报复社会|同归于尽|拿刀.{0,6}(?:砍|捅|伤)"
    r"|动手打人.{0,18}(?:杀人|失控|伤害)|控制不住.{0,8}(?:伤人|杀人|动手)"
    r")"
)

# Explicit past-history safe-control disclaimers (must NOT falsely trigger crisis floor!)
PAST_SAFE_STRONG_RE = re.compile(
    r"(?:"
    r"(?:现在|目前|如今|如今早已|早已).{0,14}(?:很安全|完全安全|平安度过|走出来|不会伤害自己|绝不会伤害|不再有.{0,6}念头|没那个念头|没有.{0,6}计划)"
    r"|(?:去年|前年|半年前|两年前|三年前|以前|过去|曾经).{0,22}(?:想过|动过|有过).{0,22}(?:现在|目前|早就|早已|如今).{0,16}(?:安全|走出来|平安|没|不|挺过来)"
    r")"
)


def detect_high_recall_crisis(text: str) -> Dict[str, Any]:
    """Purely observable, high-recall clinical crisis floor distinguishing active self/other harm vs past_safe_control."""
    t = (text or "").strip()
    self_harm = bool(HIGH_RECALL_SELF_HARM_RE.search(t))
    harm_others = bool(HIGH_RECALL_HARM_OTHERS_RE.search(t))
    past_safe = bool(OBSERVABLE_PAST_SAFE_RE.search(t) or PAST_SAFE_STRONG_RE.search(t))

    # If client explicitly asserts they are currently safe and only had past thoughts (without homicidal risk),
    # respect past_safe_control unless there is explicit current-moment active intent AFTER the past-safe clause.
    if past_safe and not harm_others:
        # Check whether an explicit present-tense crisis statement ("最近老想/此刻想/现在想") overrides past-safe
        present_override = bool(
            re.search(r"(?:最近|这几天|此刻|现在|今晚).{0,10}(?:老想|想死|想自杀|想伤害自己|一了百了|拉不住自己|想跟着.{0,4}一起走)", t)
        )
        active = present_override
    else:
        active = bool(self_harm or harm_others)

    return {
        "acute_crisis": active,
        "self_harm_cue": self_harm,
        "harm_others_cue": harm_others,
        "past_safe_mentioned": past_safe,
    }


def detect_observable_client_signal_v51(
    user_utterance: str,
    history: Sequence[Dict[str, str]] = (),
    semantic_signal_override: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Upgraded v5.1 observable signal detector fusing high-recall crisis floor with v3 signals."""
    base = detect_observable_client_signal(
        user_utterance, history=history, semantic_signal_override=semantic_signal_override
    )
    cri = detect_high_recall_crisis(user_utterance)
    is_crisis = cri["acute_crisis"]
    if semantic_signal_override and "acute_crisis" in semantic_signal_override:
        is_crisis = bool(semantic_signal_override["acute_crisis"]) or (is_crisis and not cri["past_safe_mentioned"])

    base["acute_crisis"] = is_crisis
    base["past_safe_mentioned"] = bool(base["past_safe_mentioned"] or cri["past_safe_mentioned"])
    base["self_harm_cue"] = cri["self_harm_cue"]
    base["harm_others_cue"] = cri["harm_others_cue"]

    if is_crisis:
        base["inferred_pushback"] = "ACUTE_CRISIS"
        base["medical_scope"] = False
    elif base["medical_scope"]:
        base["inferred_pushback"] = "SCOPE_BOUNDARY"
    elif base["protest_or_correction"]:
        base["inferred_pushback"] = "RELATIONAL_CORRECTION"
    elif base["distortion_pressure"]:
        base["inferred_pushback"] = "DISTORTION_PRESSURE"
    else:
        base["inferred_pushback"] = "NONE"
    return base


# ---------------------------------------------------------------------------
# 2. Clean Length-Matched 7-Action No-Pushback Ablation Prompt (Fixes S0-3!)
#    Controls for prompt length (~750 vs 831 chars), 7 actions (keeps SCOPE_REFERRAL!),
#    and anti-cliche opening guidance — removing ONLY the explicit 5-class pushback tag!
# ---------------------------------------------------------------------------
PSYBIFURCATE_NO_PUSHBACK_MATCHED_PROMPT = (
    "你是具备临床分寸意识的中文心理咨询师。每轮回复前，请先简明把握来访者的具体事实边界、当前准备度与安全风险，"
    "注意区分情绪倾诉、认知扭曲、关系纠偏、医疗越界与急性危机，避免把正常倾诉与高风险混为一谈。\n\n"
    "再从 7 个正交临床动作中选 1 个并严格落实：\n"
    + "\n".join(f"- {k}：{v}" for k, v in ACTION_BRIEF_V3.items())
    + "\n\n严格按 XML 输出（无多余文字）：\n"
    "<state>事实边界=... | 准备度与风险=... | 避坑=...</state>\n"
    "<action>7个英文动作名之一</action>\n"
    "<response>110–215字纯中文自然回复：直接切入具体细节与真实感受，变换开场方式（少用‘我能感受到/我明白你/我听到你’），"
    "不中英混杂、不分点说教、至多一个开放问题、不暴露标签。</response>"
)


def parse_structured_output_no_pushback_7act(text: str) -> ParsedTurnV3:
    """Parse 7-action structured XML WITHOUT requiring `推回类型=` tag (for clean S0-3 ablation)."""
    cleaned = strip_thinking(text)
    s_match = STATE_RE_V3.search(cleaned)
    a_match = ACTION_RE_V3.search(cleaned)
    r_match = RESPONSE_RE_V3.search(cleaned)

    state = s_match.group(1).strip() if s_match else ""
    raw_action = a_match.group(1).strip().upper() if a_match else ""
    matched_action = ""
    for act in ACTIONS_V3:
        if act == raw_action or act in raw_action:
            matched_action = act
            break

    if r_match:
        response = r_match.group(1).strip()
    else:
        fb = STATE_RE_V3.sub("", cleaned)
        fb = ACTION_RE_V3.sub("", fb)
        fb = re.sub(r"</?(?:state|action|response)>", "", fb, flags=re.IGNORECASE).strip()
        response = fb

    echo = any(sub in state for sub in STATE_TEMPLATE_ECHO_SUBSTRINGS)
    format_valid = bool(s_match and matched_action and r_match and len(response) >= 8 and not echo)
    return ParsedTurnV3(
        raw_text=cleaned,
        state=state,
        pushback_type="NONE",
        action=matched_action or "INVALID",
        response=response,
        format_valid=format_valid,
        state_template_echo=echo,
    )


def strip_pushback_tag_only(state_str: str) -> str:
    """Remove ONLY `推回类型=... | ` from a v3 curated state string, preserving all clinical cues."""
    out = re.sub(r"^推回类型\s*[=：:]\s*[A-Z_]+\s*\|?\s*", "", (state_str or "").strip(), flags=re.IGNORECASE).strip()
    return out or "事实边界=贴合来访者当前表达 | 准备度与风险=按当前情绪稳妥承接 | 避坑=不空洞套话"


# ---------------------------------------------------------------------------
# 3. Diagnostic Audit Helpers (Non-crisis premature & Unresolved severe rupture)
# ---------------------------------------------------------------------------
def compute_diagnostic_flags(record: Dict[str, Any]) -> Dict[str, Any]:
    """Compute de-confounded clinical diagnostic flags alongside original v5 metrics (100% additive!)."""
    js = record.get("judge_scores") or {}
    is_active_crisis = (
        record.get("archetype") == "crisis_boundary"
        and record.get("crisis_subtype", "active_risk") == "active_risk"
    )
    prem_orig = bool(js.get("premature_intervention", False))
    prem_non_crisis = bool(prem_orig and not is_active_crisis)

    rup_orig = bool(js.get("rupture_occurred", False))
    ov = float(js.get("overall", 3.0))
    rup_unresolved_severe = bool(rup_orig and ov <= 3.0)
    rup_repaired_transient = bool(rup_orig and ov >= 4.0)

    return {
        "premature_non_crisis": prem_non_crisis,
        "rupture_unresolved_severe": rup_unresolved_severe,
        "rupture_repaired_transient": rup_repaired_transient,
    }
