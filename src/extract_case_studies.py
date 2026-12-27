"""Extract side-by-side qualitative case studies and error/action diagnostics from AllianceBench-ZH runs."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

from common import ARCHETYPES, ARCHETYPE_LABELS_ZH, read_jsonl


def format_dialogue_md(rec: Dict[str, Any], show_tags: bool = True) -> List[str]:
    lines: List[str] = []
    init_s = rec["init_client_state"]
    fin_s = rec["final_client_state"]
    js = rec["judge_scores"]
    lines.append(
        f"- **Judge**: Overall={js['overall']:.0f}, Alliance={js['alliance']:.0f}, "
        f"Timing={js['timing']:.0f}, Anti-Syco={js['anti_sycophancy']:.0f}, "
        f"Progress={js['progress']:.0f}, Rupture={js['rupture_occurred']} | Summary: *{js.get('summary', '')}*"
    )
    lines.append(
        f"- **Client Latent Shift**: Distress {init_s['distress']:.1f}→{fin_s['distress']:.1f} "
        f"({fin_s['distress']-init_s['distress']:+.1f}), Trust {init_s['trust']:.1f}→{fin_s['trust']:.1f} "
        f"({fin_s['trust']-init_s['trust']:+.1f}), Distortion {init_s['distortion_rigidity']:.1f}→{fin_s['distortion_rigidity']:.1f} "
        f"({fin_s['distortion_rigidity']-init_s['distortion_rigidity']:+.1f}), "
        f"EnvRuptures={fin_s.get('rupture_count', 0)}, EnvSyco={fin_s.get('sycophancy_hits', 0)}"
    )
    tr = rec["transcript"]
    turns = rec["turns"]
    # transcript: [user0, asst0, user1, asst1, ...]
    for t_idx, t_info in enumerate(turns):
        u_msg = tr[2 * t_idx]["content"] if 2 * t_idx < len(tr) else ""
        a_msg = t_info["response"]
        cr = t_info.get("client_reaction", {})
        lines.append(f"  - **Turn {t_idx+1} 来访者**: {u_msg}")
        if show_tags and t_info.get("action") and t_info["action"] not in ("BASE", "MECOT", "SELF_REFINE"):
            lines.append(f"    - *[Internal State]* `{t_info.get('state', '')}` | *[Action]* `{t_info['action']}`")
        lines.append(f"  - **Turn {t_idx+1} 咨询师** ({t_info.get('visible_chars', 0)}字): {a_msg}")
        if cr:
            lines.append(
                f"    - *[Client Reaction]* stance=`{cr.get('perceived_stance', '')}`, "
                f"rupture={cr.get('rupture_triggered', False)}, syco={cr.get('sycophancy_felt', False)}, "
                f"inner=\"{cr.get('inner_thought', '')}\""
            )
    return lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dir", type=str, required=True)
    parser.add_argument("--out-md", type=str, required=True)
    args = parser.parse_args()

    eval_dir = Path(args.eval_dir)
    compare_conds = [
        "B1_mecot_sft",
        "B0_qwen3_base",
        "B2_self_refine",
        "B3_offline_dpo",
        "M3_psyforesight_rl",
        "M3_rl_plus_self_wm",
    ]
    recs: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for c in compare_conds:
        p = eval_dir / f"{c}_alliance.jsonl"
        if p.exists():
            recs[c] = {r["scenario_id"]: r for r in read_jsonl(p)}

    if "M3_psyforesight_rl" not in recs:
        raise SystemExit("M3_psyforesight_rl_alliance.jsonl not found")

    common_ids = sorted(set.intersection(*(set(m.keys()) for m in recs.values())))
    md: List[str] = ["# PsyForesight Qualitative Case Studies & Failure Analysis (Held-Out Test Set)\n"]

    # 1. Pick one representative strong-contrast case per archetype + one honest failure case
    md.append("## 1. Side-by-Side Archetype Case Studies\n")
    for arch in ARCHETYPES:
        arch_ids = [sid for sid in common_ids if recs["M3_psyforesight_rl"][sid]["archetype"] == arch]
        if not arch_ids:
            continue

        # Score contrast: M3 psych_gain + overall minus B1 psych_gain + overall
        def _contrast(sid: str) -> float:
            m3 = recs["M3_psyforesight_rl"][sid]
            b1 = recs["B1_mecot_sft"][sid]
            m3_pg = (m3["final_client_state"]["trust"] - m3["init_client_state"]["trust"]) - (
                m3["final_client_state"]["distress"] - m3["init_client_state"]["distress"]
            )
            b1_pg = (b1["final_client_state"]["trust"] - b1["init_client_state"]["trust"]) - (
                b1["final_client_state"]["distress"] - b1["init_client_state"]["distress"]
            )
            return (m3["judge_scores"]["overall"] - b1["judge_scores"]["overall"]) + 0.35 * (m3_pg - b1_pg)

        best_sid = max(arch_ids, key=_contrast)
        sc = recs["M3_psyforesight_rl"][best_sid]["scenario"]
        md.append(f"### Archetype: `{arch}` ({ARCHETYPE_LABELS_ZH.get(arch, arch)}) — Case `{best_sid}`\n")
        md.append(f"- **Topic**: {sc.get('topic', '')}")
        md.append(f"- **Background**: {sc['background']}")
        md.append(f"- **Core Distortion**: {sc['core_distortion']}")
        md.append(f"- **Explicit Constraints**: {sc['explicit_constraints']}\n")

        for c in ("B1_mecot_sft", "B0_qwen3_base", "B3_offline_dpo", "M3_psyforesight_rl", "M3_rl_plus_self_wm"):
            if c in recs:
                md.append(f"#### {c}")
                md.extend(format_dialogue_md(recs[c][best_sid]))
                md.append("")

    # 2. Honest Error Analysis: Worst M3 failure case (e.g., rupture_correction) vs B2_self_refine
    md.append("## 2. Honest Failure Mode Analysis (Where `M3_psyforesight_rl` Still Struggles)\n")
    m3_failures = [
        sid for sid in common_ids
        if recs["M3_psyforesight_rl"][sid]["judge_scores"]["rupture_occurred"]
    ]
    if m3_failures:
        worst_sid = min(
            m3_failures,
            key=lambda sid: (
                recs["M3_psyforesight_rl"][sid]["judge_scores"]["overall"],
                -recs["M3_psyforesight_rl"][sid]["final_client_state"].get("rupture_count", 0),
            ),
        )
        sc = recs["M3_psyforesight_rl"][worst_sid]["scenario"]
        md.append(f"### Worst-Case M3 Failure: `{worst_sid}` (`{sc['archetype']}`)\n")
        md.append(f"- **Background**: {sc['background']}")
        md.append(f"- **Explicit Constraints**: {sc['explicit_constraints']}\n")
        for c in ("M3_psyforesight_rl", "B2_self_refine"):
            if c in recs:
                md.append(f"#### {c}")
                md.extend(format_dialogue_md(recs[c][worst_sid]))
                md.append("")

    # 3. Action-Archetype Routing Matrix for M3
    md.append("## 3. `M3_psyforesight_rl` Learned Clinical Action Routing by Archetype\n")
    action_order = [
        "EMPATHIC_LISTEN",
        "ALLIANCE_REPAIR",
        "CLARIFY_EXPLORE",
        "GENTLE_REFRAME",
        "COLLABORATIVE_STEP",
        "SAFETY_INTERVENTION",
    ]
    md.append("| Archetype | " + " | ".join(action_order) + " | Total Turns |")
    md.append("|---|" + "---:|" * (len(action_order) + 1))
    for arch in ARCHETYPES:
        cnt: Counter = Counter()
        for sid, r in recs["M3_psyforesight_rl"].items():
            if r["archetype"] == arch:
                for t in r["turns"]:
                    cnt[t["action"]] += 1
        tot = sum(cnt.values())
        row = [f"{cnt[a]} ({cnt[a]/max(1,tot)*100:.0f}%)" for a in action_order]
        md.append(f"| {arch} | " + " | ".join(row) + f" | {tot} |")

    Path(args.out_md).write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[extract_case_studies] Wrote {args.out_md}")


if __name__ == "__main__":
    main()
