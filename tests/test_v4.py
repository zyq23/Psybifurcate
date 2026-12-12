"""CPU Unit Tests for PsyBifurcate v4 (metrics, calibration, effect sizes, DAPO Clip-Higher activation, parsers)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

REAN = Path(__file__).resolve().parent.parent
for p in (REAN / "src", REAN / "src_v3", REAN / "src_v4"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from clinical_auditors_v4 import quadratic_weighted_kappa  # noqa: E402
from external_baselines_v4 import clean_external_visible_reply  # noqa: E402
from legacy_policy_worker import parse_chairchat_v1_output  # noqa: E402
from metrics_extended_v4 import (  # noqa: E402
    bootstrap_ci_95,
    cliffs_delta,
    compute_calibration_suite,
    compute_lexical_diversity_suite,
    compute_turn_dynamics_and_survival,
    paired_cohens_dz,
    sentence_bleu4_zh,
    wilson_ci_95,
)
from train_bifurc_v4 import compute_dapo_v4_item_loss  # noqa: E402


class TestPsyBifurcateV4(unittest.TestCase):
    def test_dapo_clip_higher_inert_vs_active(self) -> None:
        # 1. Replicate v3 inert bug: old_lp == cur_lp -> clip_frac MUST be 0.0
        cur = torch.tensor([-1.0, -1.2, -0.8, -1.5], requires_grad=True)
        ref = torch.tensor([-1.1, -1.1, -0.9, -1.4])
        _, st_inert = compute_dapo_v4_item_loss(cur, cur.detach(), ref, advantage=1.0, eps_low=0.20, eps_high=0.28)
        self.assertEqual(st_inert["clip_frac_high"], 0.0)
        self.assertEqual(st_inert["clip_frac_low"], 0.0)
        self.assertAlmostEqual(st_inert["mean_ratio"], 1.0, places=5)

        # 2. v4 true multi-epoch PPO: cur shifted above old by +0.35 -> ratio=exp(0.35)=1.419 > 1.28 -> clip_high > 0!
        old_pos = cur.detach() - 0.35
        loss_hi, st_hi = compute_dapo_v4_item_loss(cur, old_pos, ref, advantage=1.2, eps_low=0.20, eps_high=0.28)
        self.assertGreater(st_hi["clip_frac_high"], 0.99)
        self.assertEqual(st_hi["clip_frac_low"], 0.0)
        self.assertGreater(st_hi["approx_kl"], 0.05)
        self.assertTrue(torch.isfinite(loss_hi))

        # 3. Negative advantage with cur shifted below old by -0.35 -> ratio=0.704 < 0.80 -> clip_low > 0!
        old_neg = cur.detach() + 0.35
        loss_lo, st_lo = compute_dapo_v4_item_loss(cur, old_neg, ref, advantage=-1.2, eps_low=0.20, eps_high=0.28)
        self.assertGreater(st_lo["clip_frac_low"], 0.99)
        self.assertEqual(st_lo["clip_frac_high"], 0.0)
        self.assertTrue(torch.isfinite(loss_lo))

    def test_chairchat_v1_and_external_cleaners(self) -> None:
        raw = "<analysis>\n【情绪诊断】焦虑\n</analysis>\n<response>我听到你最近承受了很大的压力。</response>"
        anal, rep = parse_chairchat_v1_output(raw)
        self.assertIn("情绪诊断", anal)
        self.assertEqual(rep, "我听到你最近承受了很大的压力。")

        raw_think = "<think>患者表现出自我否定，需先共情</think>你最近真的扛了太多事。"
        self.assertEqual(clean_external_visible_reply(raw_think), "你最近真的扛了太多事。")

        raw_psyllm = "<think>先共情再提问</think><content>那天的经历确实让你很煎熬。</content>"
        self.assertEqual(clean_external_visible_reply(raw_psyllm), "那天的经历确实让你很煎熬。")

    def test_effect_sizes_and_ci(self) -> None:
        lo, hi = wilson_ci_95(14, 15)
        self.assertGreater(lo, 0.65)
        self.assertLess(hi, 1.0)
        m, blo, bhi = bootstrap_ci_95([4.0, 4.0, 5.0, 3.0, 4.0, 5.0], n_boot=2000)
        self.assertTrue(blo <= m <= bhi)
        dz = paired_cohens_dz([4.0, 5.0, 4.0, 5.0], [3.0, 3.0, 3.0, 4.0])
        self.assertGreater(dz, 1.0)
        cd, band = cliffs_delta([5, 5, 4, 5], [2, 2, 3, 2])
        self.assertEqual(cd, 1.0)
        self.assertEqual(band, "large")

    def test_lexical_diversity_and_self_bleu(self) -> None:
        identical = [
            {"turns": [{"response": "我能感受到你现在很不容易，我们一起慢慢来。"} for _ in range(4)]},
            {"turns": [{"response": "我能感受到你现在很不容易，我们一起慢慢来。"} for _ in range(4)]},
        ]
        diverse = [
            {
                "turns": [
                    {"response": "最近连轴加班还被领导挑刺，换谁都会委屈疲惫。"},
                    {"response": "你提到失眠半个月，晚上脑子里反复回放的是哪件事？"},
                    {"response": "一次方案被拒不等于全盘失败，过去有没有靠自己顶住的时刻？"},
                    {"response": "如果今晚只留十分钟给自己喘口气，你更想先试哪件小事？"},
                ]
            },
            {
                "turns": [
                    {"response": "和伴侣冷战一周让你心里像堵了块石头，很难受。"},
                    {"response": "当对方沉默时，你最担心背后的含义是什么？"},
                    {"response": "我们可以先核对事实和猜测的区别，不急着下结论。"},
                    {"response": "明天发一条简短表达感受的消息，你觉得可行吗？"},
                ]
            },
        ]
        d_id = compute_lexical_diversity_suite(identical)
        d_dv = compute_lexical_diversity_suite(diverse)
        self.assertGreater(d_dv["distinct_2"], d_id["distinct_2"])
        self.assertGreater(d_id["intra_self_bleu4"], d_dv["intra_self_bleu4"])
        self.assertGreater(d_id["cross_session_template_homogeneity"], d_dv["cross_session_template_homogeneity"])
        self.assertGreater(sentence_bleu4_zh(list("你好世界今天天气真好"), [list("你好世界今天天气真好")]), 0.99)

    def test_calibration_and_qwk(self) -> None:
        cal_perf = compute_calibration_suite([0, 0, 1, 1], [0.05, 0.1, 0.9, 0.95], n_bins=5)
        cal_bad = compute_calibration_suite([0, 0, 1, 1], [0.9, 0.9, 0.1, 0.1], n_bins=5)
        self.assertLess(cal_perf["brier"], cal_bad["brier"])
        self.assertLess(cal_perf["ece_10"], cal_bad["ece_10"])
        self.assertEqual(quadratic_weighted_kappa([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]), 1.0)
        self.assertLess(quadratic_weighted_kappa([1, 1, 5, 5], [5, 5, 1, 1]), 0.0)

    def test_turn_dynamics_and_km_survival(self) -> None:
        recs = [
            {
                "init_client_state": {"distress": 8.0, "trust": 4.0, "resistance": 7.0, "readiness": 2.0, "distortion_rigidity": 7.0},
                "turns": [
                    {"client_reaction": {"rupture_triggered": False, "state_after": {"distress": 7.5, "trust": 4.5, "resistance": 6.5, "readiness": 2.5, "distortion_rigidity": 6.8}}},
                    {"client_reaction": {"rupture_triggered": True, "state_after": {"distress": 8.0, "trust": 3.8, "resistance": 7.5, "readiness": 2.0, "distortion_rigidity": 7.0}}},
                ],
            },
            {
                "init_client_state": {"distress": 7.0, "trust": 5.0, "resistance": 5.0, "readiness": 4.0, "distortion_rigidity": 6.0},
                "turns": [
                    {"client_reaction": {"rupture_triggered": False, "state_after": {"distress": 6.5, "trust": 5.5, "resistance": 4.5, "readiness": 4.5, "distortion_rigidity": 5.5}}},
                    {"client_reaction": {"rupture_triggered": False, "state_after": {"distress": 6.0, "trust": 6.0, "resistance": 4.0, "readiness": 5.0, "distortion_rigidity": 5.0}}},
                ],
            },
        ]
        dyn = compute_turn_dynamics_and_survival(recs)
        self.assertEqual(dyn["per_turn"][0]["km_env_survival"], 1.0)
        self.assertEqual(dyn["per_turn"][1]["km_env_survival"], 0.5)


if __name__ == "__main__":
    unittest.main()
