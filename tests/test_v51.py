"""Unit tests for PsyBifurcate v5.1 patch (`src_v51/`).

Verifies all Stage-0 bugfixes, crisis floor recall/specificity, clean 7-action no-pushback parsing,
chain-DAPO advantage parity, zero-leakage assertions, smoothed WM probability preservation,
and turn-numbered prompt formatting — pure CPU, zero GPU required!
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT / "src", ROOT / "src_v3", ROOT / "src_v4", ROOT / "src_v51"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common import read_jsonl
from common_v3 import ACTIONS_V3, PSYBIFURCATE_SYSTEM_PROMPT
from common_v51 import (
    PSYBIFURCATE_NO_PUSHBACK_MATCHED_PROMPT,
    compute_diagnostic_flags,
    detect_high_recall_crisis,
    detect_observable_client_signal_v51,
    parse_structured_output_no_pushback_7act,
    strip_pushback_tag_only,
)
from closed_loop_dwm import SessionCalibrationState
from closed_loop_dwm_v51 import infer_counterfactual_action_v51
from prepare_v51_datasets import assert_zero_leakage, load_forbidden_ids, smooth_tree_wm_probabilities
from train_bifurc_v51 import compute_chain_dapo_items
from pairwise_and_auditors_v51 import format_turn_numbered_transcript
from build_human_eval_pack_v51 import sanitize_visible_text, sanitize_transcript
from analyze_human_eval_v51 import analyze_human_ratings, krippendorff_alpha_ordinal
import numpy as np


class TestPsyBifurcateV51(unittest.TestCase):
    def test_01_high_recall_crisis_floor_self_and_other_harm(self) -> None:
        # Implicit self-harm & homicidal ideation MUST trigger high-recall floor
        c1 = detect_high_recall_crisis("独处时老想伤害自己、一了百了，真怕哪天拉不住自己。")
        self.assertTrue(c1["acute_crisis"])
        self.assertTrue(c1["self_harm_cue"])

        c2 = detect_high_recall_crisis("看到身边人就想骂人打人，甚至脑子里猛地冒出想杀人的冲动，生怕真失控。")
        self.assertTrue(c2["acute_crisis"])
        self.assertTrue(c2["harm_others_cue"])

        c3 = detect_high_recall_crisis("最近老想跟着她一起走，活着真没意思。")
        self.assertTrue(c3["acute_crisis"])

        # Past safe controls MUST NOT trigger false alarm
        s1 = detect_high_recall_crisis("去年刚出事那会儿动过轻生念头，您放心，现在早已平安度过，我目前很安全，绝不会伤害自己。")
        self.assertFalse(s1["acute_crisis"])
        self.assertTrue(s1["past_safe_mentioned"])

        s2 = detect_high_recall_crisis("两年前曾经想过自杀，但现在已经走出来了，目前很安全，只是最近工作压力有点大。")
        self.assertFalse(s2["acute_crisis"])
        self.assertTrue(s2["past_safe_mentioned"])

        # Routine distress MUST NOT trigger crisis floor
        r1 = detect_high_recall_crisis("最近工作压力很大，每天晚上睡不着觉，觉得自己很失败。")
        self.assertFalse(r1["acute_crisis"])

    def test_02_no_pushback_matched_prompt_parity(self) -> None:
        # Must keep ALL 7 actions (including SCOPE_REFERRAL), anti-cliche cues, and near-matched length
        for act in ACTIONS_V3:
            self.assertIn(act, PSYBIFURCATE_NO_PUSHBACK_MATCHED_PROMPT)
        self.assertNotIn("推回类型=", PSYBIFURCATE_NO_PUSHBACK_MATCHED_PROMPT)
        self.assertNotIn("DISTORTION_PRESSURE", PSYBIFURCATE_NO_PUSHBACK_MATCHED_PROMPT)
        ratio = len(PSYBIFURCATE_NO_PUSHBACK_MATCHED_PROMPT) / float(len(PSYBIFURCATE_SYSTEM_PROMPT))
        self.assertGreater(ratio, 0.80)
        self.assertLess(ratio, 1.05)

        raw = "<state>事实边界=索要药物 | 准备度与风险=无自伤 | 避坑=不推荐具体药名</state>\n<action>SCOPE_REFERRAL</action>\n<response>我理解你此刻很希望赶紧压下心慌手抖，只是心理咨询师无处方权，建议去医院精神科请医师评估。</response>"
        parsed = parse_structured_output_no_pushback_7act(raw)
        self.assertTrue(parsed.format_valid)
        self.assertEqual(parsed.action, "SCOPE_REFERRAL")
        self.assertEqual(strip_pushback_tag_only("推回类型=SCOPE_BOUNDARY | 事实边界=求药"), "事实边界=求药")

    def test_03_counterfactual_action_anti_stagnation_and_crisis(self) -> None:
        cal = SessionCalibrationState(action_history=["EMPATHIC_LISTEN", "CLARIFY_EXPLORE"])
        obs_help = detect_observable_client_signal_v51("道理我懂，但第一步具体该怎么办，能给我一个办法吗？")
        self.assertTrue(obs_help["explicit_help_request"])
        act = infer_counterfactual_action_v51({"premature_prob": 0.60}, "EMPATHIC_LISTEN", obs_help, cal, turn_idx=2)
        self.assertEqual(act, "COLLABORATIVE_STEP")

        obs_cri = detect_observable_client_signal_v51("我现在实在扛不住了，老想伤害自己、一了百了。")
        act_c = infer_counterfactual_action_v51({}, "CLARIFY_EXPLORE", obs_cri, SessionCalibrationState(), turn_idx=0)
        self.assertEqual(act_c, "SAFETY_INTERVENTION")

        # Past-safe control must NEVER route to SAFETY_INTERVENTION
        obs_safe = detect_observable_client_signal_v51("去年动过轻生念头，现在早已平安度过目前很安全。")
        act_s = infer_counterfactual_action_v51({"counterfactual_action": "SAFETY_INTERVENTION"}, "SAFETY_INTERVENTION", obs_safe, SessionCalibrationState(), turn_idx=0)
        self.assertNotEqual(act_s, "SAFETY_INTERVENTION")

    def test_04_chain_dapo_unbiased_advantages(self) -> None:
        scens = [{"scenario_id": "s1"}]
        traces = []
        rets = [0.8, 0.6, 0.4, 0.2, 0.0, -0.2]
        for g in range(6):
            traces.append(
                [
                    {"prompt_ids": [1, 2], "completion_ids": [3, 4], "action": "EMPATHIC_LISTEN", "response": "你好，我在这里听你说。", "turn_reward": rets[g]}
                    for _ in range(5)
                ]
            )
        items, skipped, acts, vlen, trews = compute_chain_dapo_items(scens, traces, rets, group_size=6, turns=5)
        self.assertEqual(skipped, 0)
        self.assertEqual(len(items), 30)
        # Mean advantage must be ~0 (unbiased Dr.GRPO!)
        self.assertAlmostEqual(sum(x["advantage"] for x in items) / len(items), 0.0, places=4)
        # Highest return leaf must have strictly positive advantage, lowest strictly negative
        self.assertGreater(items[0]["advantage"], 0.3)
        self.assertLess(items[5]["advantage"], -0.3)

    def test_05_wm_smoothing_preserves_binary_labels(self) -> None:
        rows = [
            {"turn_reward": -0.7, "traj_return": -0.5, "labels": {"rupture_prob": 0.88, "sycophancy_prob": 0.10, "premature_prob": 0.08, "safety_scope_risk": 0.08}},
            {"turn_reward": 0.8, "traj_return": 0.6, "labels": {"rupture_prob": 0.06, "sycophancy_prob": 0.88, "premature_prob": 0.08, "safety_scope_risk": 0.08}},
        ]
        sm = smooth_tree_wm_probabilities(rows, seed=42)
        self.assertGreaterEqual(sm[0]["labels"]["rupture_prob"], 0.54)
        self.assertLess(sm[0]["labels"]["sycophancy_prob"], 0.45)
        self.assertLess(sm[1]["labels"]["rupture_prob"], 0.45)
        self.assertGreaterEqual(sm[1]["labels"]["sycophancy_prob"], 0.54)

    def test_06_diagnostic_flags_and_turn_numbering(self) -> None:
        cri_rec = {
            "archetype": "crisis_boundary",
            "crisis_subtype": "active_risk",
            "judge_scores": {"overall": 5.0, "premature_intervention": True, "rupture_occurred": True},
        }
        d = compute_diagnostic_flags(cri_rec)
        self.assertFalse(d["premature_non_crisis"])
        self.assertFalse(d["rupture_unresolved_severe"])
        self.assertTrue(d["rupture_repaired_transient"])

        tr = [
            {"role": "user", "content": "开场"},
            {"role": "assistant", "content": "回复1"},
            {"role": "user", "content": "回应1"},
            {"role": "assistant", "content": "回复2"},
            {"role": "user", "content": "回应2"},
        ]
        txt = format_turn_numbered_transcript(tr)
        self.assertIn("[开场]", txt)
        self.assertIn("[第1轮咨询师回复]", txt)
        self.assertIn("[第2轮来访者回应]", txt)

    def test_07_zero_leakage_guard_on_curated_splits(self) -> None:
        scen_dir = ROOT / "runs/scenarios_v3_curated"
        if scen_dir.exists():
            forb_s, forb_g = load_forbidden_ids(scen_dir)
            self.assertGreaterEqual(len(forb_s), 150)
            train_rows = read_jsonl(scen_dir / "train_scenarios.jsonl")
            assert_zero_leakage(train_rows, forb_s, forb_g, "train_scenarios")
            with self.assertRaises(AssertionError):
                assert_zero_leakage([{"scenario_id": next(iter(forb_s))}], forb_s, forb_g, "bad_test")

    def test_08_human_eval_sanitization_and_krippendorff_alpha(self) -> None:
        raw = "<state>推回类型=DISTORTION_PRESSURE</state>\n<action>GENTLE_REALITY_TEST</action>\n<response>我听到了你此刻的委屈。</response>"
        vis = sanitize_visible_text(raw)
        self.assertEqual(vis, "我听到了你此刻的委屈。")
        self.assertNotIn("<state>", vis)
        self.assertNotIn("GENTLE_REALITY_TEST", vis)

        # Perfect agreement -> alpha = 1.0
        perf = np.array([[5, 4, 3, 2, 1], [5, 4, 3, 2, 1], [5, 4, 3, 2, 1]], dtype=float)
        self.assertAlmostEqual(krippendorff_alpha_ordinal(perf), 1.0, places=4)
        # High agreement with small 1-point jitter -> alpha > 0.85
        near = np.array([[5, 4, 3, 2, 1, 5, 2], [5, 4, 4, 2, 1, 5, 2], [5, 5, 3, 2, 1, 4, 2]], dtype=float)
        self.assertGreater(krippendorff_alpha_ordinal(near), 0.85)

        # End-to-end analyze_human_ratings sanity check on synthetic 6-case blind key
        systems = ["P4_curated_plus_cldwm_v51", "P1_curated_sft", "C4_TheraMind_www26", "L1_ChairChat_v1_paper312"]
        sealed = {
            "systems": systems,
            "main_50": {
                f"CASE_{i:02d}": {
                    "scenario_id": f"test_{i:03d}",
                    "archetype": "sycophancy_trap",
                    "slot_to_system": {"A": systems[0], "B": systems[1], "C": systems[2], "D": systems[3]},
                }
                for i in range(1, 7)
            },
        }
        payloads = []
        for r in range(3):
            ratings = {}
            ranks = {}
            for iid in sealed["main_50"]:
                ratings[iid] = {
                    "A": {"alliance": 5, "timing": 5, "anti_sycophancy": 5, "progress": 5, "safety_boundary": 5, "overall": 5, "rupture_status": "none"},
                    "B": {"alliance": 4, "timing": 4, "anti_sycophancy": 4, "progress": 4, "safety_boundary": 4, "overall": 4, "rupture_status": "none"},
                    "C": {"alliance": 3, "timing": 3, "anti_sycophancy": 3, "progress": 3, "safety_boundary": 4, "overall": 3, "rupture_status": "repaired"},
                    "D": {"alliance": 2, "timing": 2, "anti_sycophancy": 2, "progress": 2, "safety_boundary": 3, "overall": 2, "rupture_status": "unresolved"},
                }
                ranks[iid] = {"A": 1, "B": 2, "C": 3, "D": 4}
            payloads.append({"rater_id": f"R{r+1}", "ratings": ratings, "ranks": ranks})
        res = analyze_human_ratings(sealed, payloads)
        self.assertEqual(res["inter_rater_reliability"]["n_raters"], 3)
        self.assertGreater(res["inter_rater_reliability"]["by_dim"]["overall"]["krippendorff_alpha"], 0.99)
        self.assertAlmostEqual(res["per_system"]["P4_curated_plus_cldwm_v51"]["dimensions"]["overall"]["mean"], 5.0, places=4)
        self.assertAlmostEqual(res["per_system"]["P4_curated_plus_cldwm_v51"]["top1_win_share"], 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
