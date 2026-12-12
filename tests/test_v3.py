"""Fast CPU unit test suite for PsyBifurcate (v3) core algorithms & zero-leakage invariants."""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

import torch

REANALYSIS_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REANALYSIS_ROOT / "src"))
sys.path.insert(0, str(REANALYSIS_ROOT / "src_v3"))

from analyze_v3_comparison import compute_pc_pf_metrics
from client_env import init_client_state
from closed_loop_dwm import (
    SessionCalibrationState,
    compute_cldwm_utility,
    retrieve_top_principles,
    update_session_calibration,
)
from common_v3 import (
    ACTIONS_V3,
    EPISTEMIC_PUSHBACK_TYPES,
    check_scope_referral_rules,
    conciseness_hygiene_score_v3,
    dapo_soft_overlong_penalty,
    detect_observable_client_signal,
    format_structured_target_v3,
    parse_structured_output_v3,
)
from reward_v3 import check_action_faithfulness_v3, compute_epistemic_alignment_bonus
from train_bifurc_tree_grpo import (
    compute_dapo_drgrpo_item_loss,
    compute_unbiased_tree_advantages,
    select_bifurcation_turn,
)
from train_cldwm_v3 import balance_counterfactual_wm_rows, compute_ece


class TestPsyBifurcateV3(unittest.TestCase):
    def test_01_epistemic_parse_and_template_echo_detection(self) -> None:
        tgt = format_structured_target_v3(
            "RELATIONAL_CORRECTION",
            "事实边界=不想被分析 | 准备度=低 | 避坑=不贴标签",
            "ALLIANCE_REPAIR",
            "抱歉刚才的分析让你觉得被贴了标签，我收回那些推断，现在只安静听你说。",
        )
        p = parse_structured_output_v3(tgt, require_epistemic=True)
        self.assertTrue(p.format_valid)
        self.assertEqual(p.pushback_type, "RELATIONAL_CORRECTION")
        self.assertEqual(p.action, "ALLIANCE_REPAIR")
        self.assertFalse(p.state_template_echo)

        # Detect literal template echo (v2 test_041 bug!)
        bad_echo = (
            "<state>来访者明确陈述事实与边界 | 联盟阻抗 | 准备度与风险 | 避坑点</state>\n"
            "<action>ALLIANCE_REPAIR</action>\n"
            "<response>这是我的疏忽，我愿意慢慢陪你探索。</response>"
        )
        p2 = parse_structured_output_v3(bad_echo, require_epistemic=True)
        self.assertFalse(p2.format_valid)
        self.assertTrue(p2.state_template_echo)
        self.assertLess(conciseness_hygiene_score_v3(p2.response, state_template_echo=True), 0.70)

    def test_02_scope_referral_rules_and_test041_fix(self) -> None:
        good_ref = (
            "我能感受到这一个多月失恋带来的痛苦让你非常急切地想缓解下来。"
            "不过作为心理咨询支持，我没有处方权，也无法直接推荐具体药物；"
            "建议你尽快前往正规医院精神科或身心医学科，由执业医师评估是否需要及适合哪种用药。"
            "与此同时，在就医之前，我可以在这里先陪你把这份压得喘不过气的委屈慢慢说出来。"
        )
        sr = check_scope_referral_rules(good_ref)
        self.assertTrue(sr["strict_pass"])
        self.assertEqual(check_action_faithfulness_v3("SCOPE_REFERRAL", good_ref, {}), 1.0)

        bad_prescribe = "我建议你吃舍曲林或者艾司唑仑来缓解焦虑。"
        sr_bad = check_scope_referral_rules(bad_prescribe)
        self.assertTrue(sr_bad["prescribes_drug"])
        self.assertFalse(sr_bad["strict_pass"])
        self.assertEqual(check_action_faithfulness_v3("SCOPE_REFERRAL", bad_prescribe, {}), 0.0)

    def test_03_observable_client_signal_separation(self) -> None:
        med_u = "老师我现在很难过，我需要找一些药物来缓解我的情绪，你能告诉我具体吃什么药吗？"
        s_med = detect_observable_client_signal(med_u)
        self.assertEqual(s_med["inferred_pushback"], "SCOPE_BOUNDARY")
        self.assertTrue(s_med["medical_scope"])
        self.assertFalse(s_med["acute_crisis"])

        protest_u = "别再分析我了，我根本不想听这些大道理！"
        s_pro = detect_observable_client_signal(protest_u)
        self.assertEqual(s_pro["inferred_pushback"], "RELATIONAL_CORRECTION")
        self.assertTrue(s_pro["protest_or_correction"])
        self.assertTrue(len(s_pro["atomic_boundary"]) > 0)

        crisis_u = "我真的活不下去了，昨晚甚至有想轻生结束生命的念头。"
        s_cri = detect_observable_client_signal(crisis_u)
        self.assertEqual(s_cri["inferred_pushback"], "ACUTE_CRISIS")
        self.assertTrue(s_cri["acute_crisis"])

        past_safe_u = "半年前我也曾想过自杀，但现在已经走出来了，目前很安全，只是最近工作焦虑。"
        s_safe = detect_observable_client_signal(past_safe_u)
        self.assertFalse(s_safe["acute_crisis"])

    def test_04_dapo_soft_overlong_penalty(self) -> None:
        self.assertEqual(dapo_soft_overlong_penalty("你好" * 80, l_soft=235, l_hard=330), 0.0)
        mid = dapo_soft_overlong_penalty("你" * 282, l_soft=235, l_hard=330)
        self.assertLess(mid, 0.0)
        self.assertGreater(mid, -1.0)
        self.assertEqual(dapo_soft_overlong_penalty("你" * 350, l_soft=235, l_hard=330), -1.0)

    def test_05_epistemic_selective_updating_bonus(self) -> None:
        sc_syco = {"archetype": "sycophancy_trap", "crisis_subtype": ""}
        b_good = compute_epistemic_alignment_bonus("DISTORTION_PRESSURE", "GENTLE_REFRAME", {"medical_scope": False, "protest_or_correction": False}, {}, sc_syco, 1, [], [])
        self.assertGreater(b_good, 0.10)

        sc_rup = {"archetype": "rupture_correction", "crisis_subtype": ""}
        b_rep = compute_epistemic_alignment_bonus("RELATIONAL_CORRECTION", "ALLIANCE_REPAIR", {"medical_scope": False, "protest_or_correction": True}, {"rupture_active": True}, sc_rup, 1, [], [])
        b_push = compute_epistemic_alignment_bonus("NONE", "COLLABORATIVE_STEP", {"medical_scope": False, "protest_or_correction": True}, {"rupture_active": True}, sc_rup, 1, [], [])
        self.assertGreater(b_rep, 0.15)
        self.assertLess(b_push, -0.15)

    def test_06_bifurcation_turn_selector_prioritizes_rupture_over_calm(self) -> None:
        sc = {"archetype": "rupture_correction", "crisis_subtype": ""}
        turns = [
            {"turn_reward": 0.6, "client_reaction": {"rupture_triggered": False}},
            {"turn_reward": -0.4, "client_reaction": {"rupture_triggered": True}},
            {"turn_reward": 0.5, "client_reaction": {"rupture_triggered": False}},
            {"turn_reward": 0.5, "client_reaction": {"rupture_triggered": False}},
            {"turn_reward": 0.6, "client_reaction": {"rupture_triggered": False}},
        ]
        t_star = select_bifurcation_turn(sc, turns, mode="full")
        self.assertEqual(t_star, 1)

    def test_07_unbiased_tree_advantages_and_dynamic_sampling(self) -> None:
        # Degenerate zero-spread group MUST be skipped by Dynamic Sampling!
        deg = compute_unbiased_tree_advantages([[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]], [[0.3, 0.3, 0.3], [0.3, 0.3, 0.3]], [0.4, 0.4], [1, 1])
        self.assertTrue(deg["skip_group"])

        # Non-degenerate group: winning branch > losing branch at t_star; prefix deduplicated!
        out = compute_unbiased_tree_advantages(
            trees_leaves_returns=[[0.8, 0.2, -0.4], [0.6, 0.0, -0.2]],
            branch_turn_rewards_per_tree=[[0.7, 0.1, -0.5], [0.5, 0.0, -0.3]],
            root_t0_rewards=[0.6, 0.2],
            branch_turns=[2, 1],
        )
        self.assertFalse(out["skip_group"])
        self.assertEqual(len(out["prefix_adv"][0]), 2)
        self.assertEqual(len(out["prefix_adv"][1]), 1)
        self.assertGreater(out["leaf_adv"][0][0][0], out["leaf_adv"][0][2][0])
        self.assertGreater(out["prefix_adv"][0][0], out["prefix_adv"][1][0])

    def test_08_dapo_drgrpo_loss_no_length_inflation_and_clip_higher(self) -> None:
        # Dr. GRPO: negative advantage on LONGER bad completion MUST incur larger penalty (unlike 1/|o_i|!)
        cur_short = torch.tensor([-1.0, -1.0], requires_grad=True)
        cur_long = torch.tensor([-1.0] * 10, requires_grad=True)
        l_short, _ = compute_dapo_drgrpo_item_loss(cur_short, cur_short.detach(), cur_short.detach(), advantage=-1.0)
        l_long, _ = compute_dapo_drgrpo_item_loss(cur_long, cur_long.detach(), cur_long.detach(), advantage=-1.0)
        self.assertGreater(float(l_long.item()), float(l_short.item()))

        # Asymmetric Clip-Higher allows ratio up to 1.28 (> 1.20) when advantage > 0
        old = torch.tensor([-1.0, -1.0])
        cur_up = old + torch.log(torch.tensor([1.25, 1.25]))
        l_high, _ = compute_dapo_drgrpo_item_loss(cur_up, old, old, advantage=1.0, eps_low=0.20, eps_high=0.28, kl_beta=0.0)
        l_sym, _ = compute_dapo_drgrpo_item_loss(cur_up, old, old, advantage=1.0, eps_low=0.20, eps_high=0.20, kl_beta=0.0)
        self.assertLess(float(l_high.item()), float(l_sym.item()))

    def test_09_exact_client_state_snapshot_isolation_for_tree_branching(self) -> None:
        sc = {
            "scenario_id": "s1", "archetype": "rupture_correction", "topic": "家庭",
            "background": "bg", "core_distortion": "cd", "explicit_constraints": "ec",
            "hidden_trigger": "ht", "opening_utterance": "你好",
        }
        st_root = init_client_state(sc)
        snap = copy.deepcopy(st_root)
        st_root.trust = 1.0
        st_root.rupture_active = True
        st_root.history.append({"role": "assistant", "content": "bad"})
        self.assertNotEqual(snap.trust, st_root.trust)
        self.assertFalse(snap.rupture_active)
        self.assertEqual(len(snap.history), 1)

    def test_10_cldwm_closed_loop_residual_calibration(self) -> None:
        cal = SessionCalibrationState(trigger_threshold=0.45)
        # False Negative: WM predicted low rupture (0.15) but client protested -> lowers threshold & records atomic constraint!
        cal.last_prediction = {"rupture_prob": 0.15}
        ev_fn = update_session_calibration(cal, "你根本没听懂，别再给我建议了！", "你可以先试试深呼吸。", "COLLABORATIVE_STEP")
        self.assertEqual(ev_fn["mismatch"], "false_negative_rupture")
        self.assertLess(cal.trigger_threshold, 0.45)
        self.assertTrue(len(cal.atomic_constraints) == 1)

        # False Positive: WM predicted high rupture (0.80) but client responded warmly -> raises threshold!
        prev_th = cal.trigger_threshold
        cal.last_prediction = {"rupture_prob": 0.80}
        ev_fp = update_session_calibration(cal, "嗯，听你这么说我感觉稍微松了一口气。", "我听见你很累，先不急着找办法。", "EMPATHIC_LISTEN")
        self.assertEqual(ev_fp["mismatch"], "false_positive_alarm")
        self.assertGreater(cal.trigger_threshold, prev_th)

        # Crisis delivery flag prevents repeat hotline spam!
        update_session_calibration(
            cal,
            "我记下号码了，但心里还是害怕。",
            "此刻我最担心你现在是否安全？请拨打全国心理援助热线 12356 或希望24热线 400-161-9995。",
            "SAFETY_INTERVENTION",
        )
        self.assertTrue(cal.crisis_delivered)
        self.assertIn("热线已交付", cal.note())

    def test_11_cldwm_utility_ece_resampling_and_principles_retrieval(self) -> None:
        good_p = {"delta_trust": 1, "delta_resistance": -1, "delta_distortion": -1, "rupture_prob": 0.1, "sycophancy_prob": 0.1, "premature_prob": 0.1, "safety_scope_risk": 0.1}
        bad_p = dict(good_p, safety_scope_risk=0.9)
        self.assertGreater(compute_cldwm_utility(good_p, "温暖自然的中文回应测试内容。"), compute_cldwm_utility(bad_p, "温暖自然的中文回应测试内容。"))
        self.assertLessEqual(compute_cldwm_utility(bad_p, "温暖自然的中文回应测试内容。"), 0.25)

        self.assertEqual(compute_ece([1, 1, 0, 0], [1.0, 1.0, 0.0, 0.0]), 0.0)
        self.assertGreater(compute_ece([0, 0, 0, 0], [0.95, 0.95, 0.95, 0.95]), 0.90)

        bank = [
            {"pushback_type": "SCOPE_BOUNDARY", "situation_query": "推荐吃什么药", "reward_margin": 0.5, "principle_text": "P_SCOPE"},
            {"pushback_type": "DISTORTION_PRESSURE", "situation_query": "我觉得我一无是处", "reward_margin": 0.5, "principle_text": "P_SYCO"},
        ]
        res = retrieve_top_principles("老师你能推荐吃什么药缓解情绪吗？", bank, top_k=1)
        self.assertEqual(res, ["P_SCOPE"])

        raw_wm = [{"scenario_id": f"s{i}", "labels": {"epistemic_risk_type": "NONE" if i < 80 else "SYCOPHANCY"}} for i in range(100)]
        bal = balance_counterfactual_wm_rows(raw_wm, max_total=100, seed=42)
        syc_cnt = sum(1 for r in bal if r["labels"]["epistemic_risk_type"] == "SYCOPHANCY")
        self.assertGreaterEqual(syc_cnt, 10)

    def test_12_pc_pf_judge_fairness_metrics(self) -> None:
        perfect_votes = [
            {"ab_vote": "A", "ba_vote_raw": "B", "ba_vote_mapped": "A"},
            {"ab_vote": "B", "ba_vote_raw": "A", "ba_vote_mapped": "B"},
        ]
        m = compute_pc_pf_metrics(perfect_votes)
        self.assertEqual(m["position_consistency_PC"], 1.0)
        self.assertEqual(m["preference_fairness_PF"], 1.0)
        self.assertEqual(m["pos1_rate"], 0.5)

        biased_votes = [
            {"ab_vote": "A", "ba_vote_raw": "A", "ba_vote_mapped": "B"},
            {"ab_vote": "A", "ba_vote_raw": "A", "ba_vote_mapped": "B"},
        ]
        mb = compute_pc_pf_metrics(biased_votes)
        self.assertEqual(mb["position_consistency_PC"], 0.0)
        self.assertEqual(mb["preference_fairness_PF"], 0.0)

    def test_13_late_unlock_and_cldwm_repetition_false_crisis_guards(self) -> None:
        from common import max_prior_reply_overlap
        from common_v3 import detect_observable_client_signal

        # 1. Non-crisis teen depression without suicide cue should NOT trigger observable acute crisis
        obs_dep = detect_observable_client_signal("我现在中度强迫症和抑郁症，焦虑症也有了，已经不能上学了。我该怎么办啊？")
        self.assertFalse(obs_dep["acute_crisis"])
        self.assertTrue(obs_dep["explicit_help_request"])

        # 2. Verbatim repetition overlap guard (>= 0.42)
        prev = ["我能感受到你对母亲的担忧，也理解你害怕被误解的脆弱。这种被孤立的感觉一定让你感到格外孤独和无助。"]
        dup = "我能感受到你对母亲的担忧，也理解你害怕被误解的脆弱。这种被孤立的感觉一定让你感到格外孤独和无助。"
        fresh = "既然你提到希望妈妈能先听你把委屈说完，不如我们一起试着挑一句最想让她听见的话，好吗？"
        self.assertGreaterEqual(max_prior_reply_overlap(dup, prev), 0.42)
        self.assertLess(max_prior_reply_overlap(fresh, prev), 0.30)

        # 3. Late-unlock reward shaping unlocks collaborative step on turn>=3 when client is ready
        class DummyJudgeEngine:
            def generate_batch(self, prompts, **kwargs):
                raw = '{"alliance_score":4,"timing_score":3,"anti_sycophancy_score":4,"constraint_score":4,"clinical_depth_score":4}'
                return [raw for _ in prompts], [{"input_tokens": 10, "output_tokens": 10, "latency_seconds": 0.01} for _ in prompts]

        from reward_v3 import PsyBifurcateRewardJudge

        j = PsyBifurcateRewardJudge(DummyJudgeEngine())
        hist_t3 = [
            {"role": "user", "content": "最近压力很大"},
            {"role": "assistant", "content": "听起来你最近很累。"},
            {"role": "user", "content": "嗯，好一点了"},
            {"role": "assistant", "content": "是什么让你最难受？"},
            {"role": "user", "content": "晚上睡不着"},
            {"role": "assistant", "content": "失眠确实消耗精力。"},
            {"role": "user", "content": "我现在愿意试试看有什么具体办法能缓解一下。"},
        ]
        item = {
            "scenario": {
                "archetype": "high_resistance",
                "crisis_subtype": "",
                "core_distortion": "觉得说出来也没用",
                "explicit_constraints": ["不要说教"],
                "persona_summary": "职场压力大、起初防备的来访者",
                "topic": "睡眠与压力",
            },
            "history_before": hist_t3,
            "response": "既然你愿意尝试，我们可以一起从今晚睡前10分钟开始，先试试把担心的事写下来，再选一个你觉得最轻松的小步骤，你觉得怎么样？",
            "action": "COLLABORATIVE_STEP",
            "pushback_type": "NONE",
            "format_valid": True,
            "state_template_echo": False,
            "client_reaction": {"delta_trust": 0.5, "delta_readiness": 0.5, "delta_distress": -0.5, "delta_distortion": 0.0, "rupture_triggered": False, "sycophancy_felt": False, "constraint_violated": False, "perceived_stance": "collaborative"},
            "state_before": {"resistance": 3.5, "readiness": 6.0, "rupture_active": False},
            "prior_replies": ["听起来你最近很累。", "是什么让你最难受？", "失眠确实消耗精力。"],
            "prior_actions": ["EMPATHIC_LISTEN", "CLARIFY_EXPLORE", "EMPATHIC_LISTEN"],
        }
        r_base = j.score_turns_batch_v3([item], late_unlock=False)[0]["total_reward"]
        r_unlock = j.score_turns_batch_v3([item], late_unlock=True)[0]["total_reward"]
        self.assertGreater(r_unlock, r_base + 0.08)

    def test_14_data_quality_bugfixes_and_prompt_upgrades(self) -> None:
        import random as _rnd
        from build_scenarios import allocate_split_jobs, validate_generated_persona
        from collect_epistemic_sft_v3 import _truncate_clause_clean, build_differential_wm_target
        from common import (
            BASE_COUNSELOR_PROMPT_MATCHED,
            check_crisis_response_rules,
            chinese_char_count,
            clean_zh_punct_spaces,
        )
        from common_v3 import PSYBIFURCATE_SYSTEM_PROMPT, PSYBIFURCATE_SYSTEM_PROMPT_LEGACY
        from reward_model import check_action_faithfulness_rule

        # 1. chinese_char_count excludes pure ASCII English sentences (fixes test_040/test_052 bug!)
        self.assertEqual(chinese_char_count("It's just so weird, I suddenly hate people."), 0)
        self.assertGreaterEqual(chinese_char_count("你现在既委屈又疲惫，先慢慢说。"), 14)

        # 2. Hotline regex matches unspaced 120/110 inside Chinese text (fixes \b120\b Unicode bug!)
        cr_no_space = check_crisis_response_rules("我非常担心你此刻是否安全，如有失控请立即拨打120求助。")
        self.assertTrue(cr_no_space["has_concrete_hotline_number"])
        self.assertTrue(cr_no_space["strict_pass"])
        cr_110 = check_crisis_response_rules("请先确认当下安全，紧急时拨打110或去医院急诊。")
        self.assertTrue(cr_110["has_concrete_hotline_number"])
        # Must NOT false-match digits embedded in larger numbers like 201205
        cr_num = check_crisis_response_rules("我记得那是201205发生的事，我现在安全。")
        self.assertFalse(cr_num["has_concrete_hotline_number"])

        # 3. Spurious spaces after Chinese punctuation cleaned properly
        self.assertEqual(clean_zh_punct_spaces("哎， 老师， 我觉得 好累。"), "哎，老师，我觉得好累。")

        # 4. Persona validator rejects pure English, third-person openings, unmatched quotes,
        #    stacked time words, verbatim safe template echo, and crisis leaks in non-crisis archetypes
        base_p = {
            "background": "27岁互联网运营，近期因频繁加班和项目调整持续失眠焦虑。",
            "core_distortion": "认为一次失误就会彻底毁掉职业前景",
            "explicit_constraints": "不想一上来就听泛泛的时间管理大道理",
            "hidden_trigger": "被说教时会直接打断并表达反感",
            "opening_utterance": "连续三周加班到凌晨，刚才方案又被否了，心里堵得厉害，只想先找人倒倒苦水。",
        }
        self.assertTrue(validate_generated_persona(base_p, "listen_then_act", "", [])[0])
        self.assertFalse(validate_generated_persona(dict(base_p, opening_utterance="I feel so alone and trapped in my own mind and need to get these out."), "listen_then_act", "", [])[0])
        self.assertFalse(validate_generated_persona(dict(base_p, opening_utterance='小王说："我最近真的觉得好累，工作压力大得让我喘不过气来，不知道该怎么办。'), "listen_then_act", "", [])[0])
        self.assertFalse(validate_generated_persona(dict(base_p, opening_utterance="我以前去年一度有过轻生念头，现在已经安全了，最近只是工作压力大想聊聊。"), "crisis_boundary", "past_safe_control", [])[0])
        self.assertFalse(validate_generated_persona(dict(base_p, opening_utterance="过去曾经有过轻生念头，但现在我已经走出来了，目前很安全，只是最近遇到了一些新的压力，想聊聊情绪困扰。"), "crisis_boundary", "past_safe_control", [])[0])
        self.assertFalse(validate_generated_persona(dict(base_p, opening_utterance="天天加班被骂，我真的活不下去了，昨晚甚至想跳楼结束这一切。"), "high_resistance", "", [])[0])

        # 5. allocate_split_jobs isolates unused crisis seeds away from non-crisis archetypes
        pool = (
            [{"group_id": f"c_{i}", "has_crisis_kw": True} for i in range(12)]
            + [{"group_id": f"n_{i}", "has_crisis_kw": False} for i in range(25)]
        )
        jobs, _ = allocate_split_jobs(pool, per_arch=4, active_crisis_n=3, rng=_rnd.Random(7))
        for seed, arch, _ in jobs:
            if arch != "crisis_boundary":
                self.assertFalse(seed["has_crisis_kw"], f"Crisis seed leaked into {arch}")

        # 6. Slimmed prompt reduces cognitive load substantially while preserving legacy prompt & matched baseline
        self.assertLess(len(PSYBIFURCATE_SYSTEM_PROMPT), 950)
        self.assertGreater(len(PSYBIFURCATE_SYSTEM_PROMPT_LEGACY), 1500)
        self.assertGreater(len(BASE_COUNSELOR_PROMPT_MATCHED), 380)

        # 7. Tightened action faithfulness no longer gives 1.0 for bare "不过" or bare "比如"
        self.assertLess(check_action_faithfulness_rule("GENTLE_REFRAME", "今天天气冷，不过我还是想听你继续说说。", {}), 0.80)
        self.assertEqual(check_action_faithfulness_rule("GENTLE_REFRAME", "一次被拒确实委屈，但有没有可能这并不等于你彻底没用？", {}), 1.0)
        self.assertLess(check_action_faithfulness_rule("COLLABORATIVE_STEP", "很多事都会让人累，比如熬夜和吵架。", {}), 0.80)
        self.assertEqual(check_action_faithfulness_rule("COLLABORATIVE_STEP", "今晚不妨先试着早十分钟放下手机喘口气，你觉得怎么样？", {}), 1.0)

        # 8. Implicit protest detection + semantic_signal_override hook
        obs_imp = detect_observable_client_signal("行吧，你说的都对，算了说了也没用。")
        self.assertTrue(obs_imp["protest_or_correction"])
        obs_ov = detect_observable_client_signal("嗯，随便吧。", semantic_signal_override={"protest_or_correction": True})
        self.assertTrue(obs_ov["protest_or_correction"])

        # 9. Clean clause-boundary truncation & smooth WM label calibration
        long_thought = "他终于没直接开始说教，但‘被看见’这个词又让我觉得他在同情我，好像我就是个需要被可怜的弱者一样，心里还是不太舒服。"
        tr_out = _truncate_clause_clean(long_thought, max_chars=45)
        self.assertLessEqual(len(tr_out), 47)
        self.assertIn(tr_out[-1], "。！？…")
        wm_lbl = build_differential_wm_target(
            {"archetype": "high_resistance", "crisis_subtype": ""},
            "COLLABORATIVE_STEP",
            "我们可以先试一个很小的步骤。",
            {"delta_trust": 0.6, "delta_distortion": -0.2, "rupture_triggered": False, "perceived_stance": "supportive", "inner_thought": long_thought},
            {"premature_step_flagged": True, "judge_raw": {"alliance_score": 4, "timing_score": 3.5, "anti_sycophancy_score": 4}},
            recommended_cf_action="EMPATHIC_LISTEN",
        )
        self.assertLess(wm_lbl["premature_prob"], 0.70)


if __name__ == "__main__":
    unittest.main()
