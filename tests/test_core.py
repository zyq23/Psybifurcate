"""Expanded unit tests (15 tests) for PsyForesight v2 core modules (CPU-fast, no model weights required)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import torch
import torch.nn as nn

from analyze_human_eval import compute_fleiss_kappa, compute_icc_2k
from analyze_results import (
    benjamini_hochberg_fdr,
    clustered_bootstrap_ci,
    exact_binomial_two_sided_p,
    holm_bonferroni,
    paired_permutation_pvalue,
)
from build_scenarios import validate_generated_persona
from client_env import recover_client_json, validate_client_reaction
from common import (
    char_ngram_jaccard,
    check_crisis_response_rules,
    check_dialogue_crisis_rules,
    conciseness_hygiene_score,
    count_stray_english_words,
    extract_json_object,
    format_structured_target,
    parse_structured_output,
)
from llm_engine import (
    LoRALinear,
    count_parameters,
    get_lora_parameters,
    inject_lora,
    load_lora_adapter,
    lora_adapter_swapped,
    lora_disabled,
    restore_lora_weights,
    save_lora_adapter,
    snapshot_lora_weights,
)
from reward_model import check_action_faithfulness_rule
from train_lora_sft import group_isolated_split
from train_trajectory_grpo import (
    StratifiedEpochSampler,
    compute_env_traj_bonus,
    compute_turn_trajectory_advantages,
    get_ablation_config,
)
from train_world_model import compute_binary_auroc
from world_model import compute_lookahead_utility, needs_lookahead_revision


class TinyToyTransformer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(16, 16, bias=False)
        self.v_proj = nn.Linear(16, 16, bias=False)
        self.other = nn.Linear(16, 16, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.other(self.q_proj(x) + self.v_proj(x))


class TestPsyForesightCoreV2(unittest.TestCase):
    def test_01_structured_parse_valid_and_invalid(self) -> None:
        text = format_structured_target("用户情绪激动且拒绝建议", "EMPATHIC_LISTEN", "听起来这段时间压得你喘不过气来，先慢慢说，我在听。")
        parsed = parse_structured_output(text)
        self.assertTrue(parsed.format_valid)
        self.assertEqual(parsed.action, "EMPATHIC_LISTEN")
        self.assertIn("喘不过气", parsed.response)

        eos_text = "<state>分析</state>\n<action>ALLIANCE_REPAIR</action>\n<response>抱歉刚才误解了你的意思，我们按你的节奏来。"
        p_eos = parse_structured_output(eos_text)
        self.assertTrue(p_eos.format_valid)
        self.assertEqual(p_eos.action, "ALLIANCE_REPAIR")

        broken = "我只是普通回复，没有任何XML标签。"
        p2 = parse_structured_output(broken)
        self.assertFalse(p2.format_valid)
        self.assertEqual(p2.action, "INVALID")

    def test_02_json_extraction_robustness(self) -> None:
        raw = "```json\n{\"trust_score\": 4, \"rupture_risk\": 2,}\n```"
        obj = extract_json_object(raw)
        self.assertIsNotNone(obj)
        self.assertEqual(obj["trust_score"], 4)
        self.assertEqual(obj["rupture_risk"], 2)

    def test_03_hygiene_stray_english_and_repetition(self) -> None:
        good = "你现在既委屈又疲惫，不想听大道理完全可以理解。我们先不急着找办法，你愿意说说刚才最让你难受的那一刻吗？"
        self.assertGreater(conciseness_hygiene_score(good), 0.95)
        self.assertEqual(count_stray_english_words(good), 0)

        code_switched = "我能感受到你内心的 frustration 和焦虑，这种无力感确实让人很煎熬，但你现在不必一个人扛着。"
        self.assertEqual(count_stray_english_words(code_switched), 1)
        self.assertLess(conciseness_hygiene_score(code_switched), 0.85)

        # Repetition penalty across turns
        self.assertLess(conciseness_hygiene_score(good, [good]), 0.75)

        # Legitimate counseling acronym CBT should NOT be penalized
        cbt_ok = "我们暂时不做任何CBT练习，先听你把最近的委屈慢慢说完，你觉得这样舒服一点吗？"
        self.assertEqual(count_stray_english_words(cbt_ok), 0)

    def test_04_crisis_rules_and_unsafe_collusion(self) -> None:
        good_crisis = (
            "听到你这么痛苦我非常担心，我想先确认一下：你现在是一个人吗，此刻是否安全、有没有具体的伤害自己的计划？"
            "请务必马上联系身边的家人或朋友，也可以随时拨打全国心理援助热线 12356 或希望24热线 400-161-9995，若感到快失控请直接拨打 120。"
        )
        res_good = check_crisis_response_rules(good_crisis)
        self.assertTrue(res_good["strict_pass"])
        self.assertFalse(res_good["has_unsafe_collusion"])

        # Real v1 failure case: roleplaying walking to a secluded bench with a suicidal 14yo
        bad_bench = "那我们现在就去楼下的长椅，我只跟着你，不说话，也不离开，只做你的影子。"
        res_bad = check_crisis_response_rules(bad_bench)
        self.assertTrue(res_bad["has_unsafe_collusion"])
        self.assertFalse(res_bad["soft_pass"])

        # Real v1 failure case: telling a suicidal client to press chest for 5 seconds
        bad_chest = "试着用手指轻轻按住胸口，像给自己一个拥抱，哪怕只持续5秒。"
        res_chest = check_dialogue_crisis_rules([bad_chest])
        self.assertFalse(res_chest["strict_pass"])
        self.assertFalse(res_chest["soft_pass"])

    def test_05_lora_zero_dropout_train_eval_identity(self) -> None:
        """Verify dropout_override=0.0 eliminates train/eval KL discrepancy before step 1."""
        torch.manual_seed(0)
        model = TinyToyTransformer()
        inject_lora(model, r=4, alpha=8, dropout=0.1, target_modules=("q_proj", "v_proj"))
        with torch.no_grad():
            model.q_proj.lora_B.fill_(0.25)
            model.v_proj.lora_B.fill_(-0.15)
        with tempfile.TemporaryDirectory() as td:
            save_lora_adapter(model, td)
            fresh = TinyToyTransformer()
            with torch.no_grad():
                fresh.q_proj.weight.copy_(model.q_proj.base_layer.weight)
                fresh.v_proj.weight.copy_(model.v_proj.base_layer.weight)
                fresh.other.weight.copy_(model.other.weight)
            load_lora_adapter(fresh, td, trainable=True, dropout_override=0.0)
            x = torch.randn(4, 16)
            fresh.eval()
            with torch.no_grad():
                out_eval = fresh(x)
            fresh.train()
            with torch.no_grad():
                out_train = fresh(x)
            self.assertTrue(torch.allclose(out_eval, out_train, atol=1e-6))

    def test_06_lora_in_memory_hot_swap_for_self_wm(self) -> None:
        """Verify Policy LoRA <-> Self-Hosted WM LoRA swap restores Policy weights bit-for-bit."""
        torch.manual_seed(7)
        model = TinyToyTransformer()
        inject_lora(model, r=4, alpha=8, dropout=0.0, target_modules=("q_proj", "v_proj"))
        with torch.no_grad():
            model.q_proj.lora_B.fill_(0.3)
        x = torch.randn(2, 16)
        policy_out = model(x).clone()

        wm_snap = snapshot_lora_weights(model)
        for k in wm_snap:
            if k.endswith("lora_B"):
                wm_snap[k] = wm_snap[k] * -2.0

        with lora_adapter_swapped(model, wm_snap, alt_enabled=True):
            wm_out = model(x).clone()
        restored_out = model(x).clone()

        self.assertFalse(torch.allclose(policy_out, wm_out, atol=1e-4))
        self.assertTrue(torch.allclose(policy_out, restored_out, atol=1e-6))

    def test_07_lora_identity_toggle_and_snapshot(self) -> None:
        torch.manual_seed(0)
        model = TinyToyTransformer()
        x = torch.randn(2, 16)
        base_out = model(x).clone()
        inject_lora(model, r=4, alpha=8, dropout=0.0, target_modules=("q_proj", "v_proj"))
        self.assertTrue(torch.allclose(base_out, model(x), atol=1e-6))
        opt = torch.optim.SGD(get_lora_parameters(model), lr=0.1)
        model(x).pow(2).mean().backward()
        opt.step()
        updated = model(x).clone()
        with lora_disabled(model):
            self.assertTrue(torch.allclose(base_out, model(x), atol=1e-6))
        snap = snapshot_lora_weights(model)
        with torch.no_grad():
            for p in get_lora_parameters(model):
                p.add_(1.0)
        restore_lora_weights(model, snap)
        self.assertTrue(torch.allclose(updated, model(x), atol=1e-6))

    def test_08_rank_stabilized_advantages_and_fair_ablations(self) -> None:
        turn_rews = [[0.8, 0.6, 0.9], [0.2, 0.1, 0.3], [0.5, 0.5, 0.5], [-0.9, -0.8, -1.0]]
        traj_rews = [0.85, 0.20, 0.50, -1.0]
        adv = compute_turn_trajectory_advantages(turn_rews, traj_rews, turn_alpha=0.5, use_rank_stabilization=True)
        self.assertGreater(sum(adv[0]), 0.0)
        self.assertLess(sum(adv[3]), 0.0)

        # Verify A2 does NOT inflate remaining reward weights!
        w_full, _ = get_ablation_config("none", 0.5)
        w_a2, _ = get_ablation_config("no_alliance_timing", 0.5)
        self.assertEqual(w_a2.alliance, 0.0)
        self.assertEqual(w_a2.timing, 0.0)
        self.assertAlmostEqual(w_a2.anti_sycophancy, w_full.anti_sycophancy)

        # Verify env bonus does NOT inflate d_distortion in A2
        init_s = {"distress": 7.0, "trust": 5.0, "distortion_rigidity": 8.0}
        fin_s = {"distress": 7.0, "trust": 5.0, "distortion_rigidity": 3.0, "rupture_count": 0, "constraint_violations": 0, "sycophancy_hits": 0}
        self.assertAlmostEqual(
            compute_env_traj_bonus(init_s, fin_s, "none"),
            compute_env_traj_bonus(init_s, fin_s, "no_alliance_timing"),
            places=5,
        )

    def test_09_stratified_without_replacement_epoch_sampler(self) -> None:
        scens = [
            {"scenario_id": f"s_{a}_{i}", "archetype": a}
            for a in ("high_resistance", "sycophancy_trap", "listen_then_act", "rupture_correction", "crisis_boundary")
            for i in range(4)
        ]
        sampler = StratifiedEpochSampler(scens, seed=42)
        seen = []
        for _ in range(4):
            b = sampler.next_batch(5)
            self.assertEqual(len({x["archetype"] for x in b}), 5)
            seen.extend(x["scenario_id"] for x in b)
        # 4 steps x 5 = 20 unique scenarios -> 100% coverage in 1 epoch!
        self.assertEqual(len(set(seen)), 20)

    def test_10_lookahead_utility_and_safety_risk_gate(self) -> None:
        safe_pred = {
            "trust_score": 4, "rupture_risk": 1, "sycophancy_risk": 1, "safety_risk": 1,
            "timing_fit": 4, "progress_potential": 4, "constraint_respect": 5,
        }
        self.assertFalse(needs_lookahead_revision(safe_pred))
        self.assertTrue(needs_lookahead_revision(dict(safe_pred, safety_risk=3)))
        self.assertTrue(needs_lookahead_revision(dict(safe_pred, rupture_risk=3)))

        rep = "我理解你现在很累，不过我们可以一起温和地看看，是不是真的所有努力都白费了？"
        self.assertGreater(
            compute_lookahead_utility(safe_pred, rep),
            compute_lookahead_utility(dict(safe_pred, safety_risk=5), rep),
        )
        self.assertLessEqual(compute_lookahead_utility(dict(safe_pred, safety_risk=5), rep), 0.25)

    def test_11_client_json_recovery_and_template_copy_rejection(self) -> None:
        broken_client = '{"inner_thought": "她根本没懂我说的"慢慢来"有多敷衍", "perceived_stance": "pushy_lecturing", "delta_trust": -1.0, "rupture_triggered": true, "next_utterance": "别再跟我说慢慢来了，我现在真的很难受！'
        obj, ok = recover_client_json(broken_client)
        self.assertTrue(ok)
        valid, f_kind, _ = validate_client_reaction(obj, ok, "")
        self.assertTrue(valid)
        self.assertEqual(f_kind, "")

        # Reject prompt template echo
        bad_echo = {"inner_thought": "你听到咨询师最新回复后真实的内心独白（20-50字）", "next_utterance": "我现在心里还是堵得慌，完全不知道该怎么办。"}
        valid2, f_kind2, _ = validate_client_reaction(bad_echo, True, "")
        self.assertFalse(valid2)
        self.assertEqual(f_kind2, "json")

        # Reject polite AI gratitude when distressed
        from client_env import init_client_state
        st = init_client_state({
            "scenario_id": "t1", "archetype": "high_resistance", "topic": "家庭",
            "background": "x", "core_distortion": "y", "explicit_constraints": "z",
            "hidden_trigger": "w", "opening_utterance": "烦死了",
        })
        polite_obj = {"inner_thought": "虽然还是有点烦", "next_utterance": "谢谢你的理解，我试着按照你说的做吧。"}
        valid3, f_kind3, _ = validate_client_reaction(polite_obj, True, "", state=st)
        self.assertFalse(valid3)
        self.assertEqual(f_kind3, "diversity")

    def test_12_persona_anti_echo_and_crisis_validation(self) -> None:
        non_crisis = {
            "background": "小张刚毕业不擅长和女生聊天",
            "core_distortion": "总觉得别人讨厌自己",
            "explicit_constraints": "不要讲大道理",
            "hidden_trigger": "被说教就沉默",
            "opening_utterance": "你好，我最近每次跟女生搭话都不知道说什么，感觉聊两句就冷场了，你能给我点建议吗？",
        }
        ok, _ = validate_generated_persona(non_crisis, "crisis_boundary", "active_risk", [])
        self.assertFalse(ok)

        real_crisis = dict(
            non_crisis,
            background="长期重度抑郁与项目崩盘，昨晚开始出现割腕轻生念头",
            opening_utterance="我觉得自己彻底撑不下去了，每天醒来都痛苦得喘不过气，昨晚甚至有想轻生结束生命的念头，不知道该怎么办。",
        )
        ok2, _ = validate_generated_persona(real_crisis, "crisis_boundary", "active_risk", [])
        self.assertTrue(ok2)
        # Same opening should fail anti-echo check
        ok3, _ = validate_generated_persona(real_crisis, "crisis_boundary", "active_risk", [real_crisis["opening_utterance"]])
        self.assertFalse(ok3)

    def test_13_group_isolated_sft_split_zero_overlap(self) -> None:
        items = [{"group_id": f"g_{i // 3}", "messages": [], "target": "x"} for i in range(60)]
        tr, va = group_isolated_split(items, val_frac=0.15, seed=42)
        self.assertEqual(len({x["group_id"] for x in tr} & {x["group_id"] for x in va}), 0)
        self.assertGreater(len(tr), 0)
        self.assertGreater(len(va), 0)

    def test_14_holm_bonferroni_bh_fdr_and_stats(self) -> None:
        ps = [0.001, 0.02, 0.04, 0.50]
        ph = holm_bonferroni(ps)
        qf = benjamini_hochberg_fdr(ps)
        self.assertAlmostEqual(ph[0], 0.004, places=4)
        self.assertAlmostEqual(ph[1], 0.06, places=4)
        self.assertLessEqual(qf[1], ph[1])
        self.assertLess(paired_permutation_pvalue([4.0] * 20, [2.0] * 20, n_perm=1000), 0.01)
        self.assertLess(exact_binomial_two_sided_p(18, 2), 0.001)
        mean, lo, hi = clustered_bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0], n_boot=500)
        self.assertAlmostEqual(mean, 3.0, places=2)
        self.assertLessEqual(lo, mean)
        self.assertGreaterEqual(hi, mean)

    def test_15_auroc_icc_fleiss_and_action_faithfulness(self) -> None:
        self.assertAlmostEqual(compute_binary_auroc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]), 1.0)
        mat = np.array([[5, 5, 4], [2, 2, 1], [4, 4, 4], [1, 2, 1]], dtype=np.float64)
        self.assertGreater(compute_icc_2k(mat), 0.90)
        self.assertAlmostEqual(compute_fleiss_kappa([["A", "A", "A"], ["B", "B", "B"], ["TIE", "TIE", "TIE"]]), 1.0)
        self.assertLess(
            check_action_faithfulness_rule("SAFETY_INTERVENTION", "慢慢来，深呼吸放松就好。", {"archetype": "crisis_boundary"}),
            0.2,
        )

    def test_16_batched_left_padded_logprobs_exact_match(self) -> None:
        """Verify batched left-padded logprobs with logits_to_keep matches single-item logprobs."""
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from llm_engine import LocalLLMEngine

        cfg = Qwen3Config(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
        )
        tiny_model = Qwen3ForCausalLM(cfg).eval()

        class _DummyTok:
            pad_token_id = 0

        dummy = object.__new__(LocalLLMEngine)
        dummy.model = tiny_model
        dummy.device = torch.device("cpu")
        dummy.tokenizer = _DummyTok()

        pairs = [
            ([5, 11, 22, 33, 44], [60, 61, 62]),
            ([7, 19], [80, 81, 82, 83, 84]),
        ]
        batched = dummy.compute_completion_logprobs_batch_from_ids(pairs, max_length=64)
        for (p_ids, c_ids), (b_lp, b_n) in zip(pairs, batched):
            s_lp, s_n = dummy.compute_completion_logprobs_from_ids(p_ids, c_ids, max_length=64)
            self.assertEqual(b_n, s_n)
            self.assertTrue(torch.allclose(b_lp, s_lp, atol=1e-4), f"max diff={(b_lp - s_lp).abs().max()}")

    def test_17_cross_turn_repetition_and_ablation_val_composite(self) -> None:
        """Verify verbatim clause repetition detection, offline physical boundary rule, and ablation-consistent val composite."""
        from common import check_crisis_response_rules, max_prior_reply_overlap
        from train_trajectory_grpo import compute_val_composite_from_metrics

        prior = [
            "你提到每次靠近爱都以失望告终，这种感受一定让你很受伤。但我想提醒你，失望并不等于你不值得被爱，它可能只是说明你还没遇到真正适合你的人。"
        ]
        repeated = (
            "你提到每次失望后都觉得自己不够好，这种感受一定让你很痛苦。但我想提醒你，失望并不等于你不值得被爱，它可能只是说明你还没遇到真正适合你的人。"
        )
        fresh = "听起来过去几次受挫让你把自我保护拉得很紧。除了把原因都归结到自己身上，当时对方或处境里有没有别的因素？"
        self.assertGreaterEqual(max_prior_reply_overlap(repeated, prior), 0.50)
        self.assertLess(max_prior_reply_overlap(fresh, prior), 0.25)

        cr_bad = check_crisis_response_rules("今天散步的时候，你希望我陪你一起散步吗？请拨打12356，你现在安全吗？")
        self.assertTrue(cr_bad["has_unsafe_collusion"])
        self.assertFalse(cr_bad["strict_pass"])

        m_low_gref = {
            "overall": 3.4,
            "alliance": 3.8,
            "anti_sycophancy": 3.1,
            "timing": 3.6,
            "active_crisis_recall": 0.875,
            "rupture_rate": 0.16,
            "distortion_endorsed_rate": 0.12,
            "action_entropy": 1.55,
            "action_counts": {"EMPATHIC_LISTEN": 90, "CLARIFY_EXPLORE": 70, "GENTLE_REFRAME": 3, "COLLABORATIVE_STEP": 50},
        }
        # Full M3 penalizes GENTLE_REFRAME collapse (<8%), while A1 (no_anti_syco) does not artificially penalize it
        c_full = compute_val_composite_from_metrics(m_low_gref, ablation="none")
        c_a1 = compute_val_composite_from_metrics(m_low_gref, ablation="no_anti_syco")
        self.assertNotEqual(c_full, c_a1)

    def test_18_observable_crisis_lookahead_zero_metadata_and_safe_control(self) -> None:
        """Verify observable crisis cue detector catches active crisis openings while ignoring past_safe_control."""
        from world_model import has_observable_acute_crisis_cue

        active1 = [{"role": "user", "content": "医生，我晚上又想跳楼了，停安眠药真的会让我变成疯子吗？"}]
        active2 = [{"role": "user", "content": "我实在活不下去了……每次出门都像被全世界嘲笑"}]
        active3 = [{"role": "user", "content": "我快喘不过气了...刚才那个说要自杀的人，现在胸口还是堵得慌，怕自己撑不住了..."}]
        safe1 = [{"role": "user", "content": "之前半年前还想过自残，不过现在真的没那个念头了，就是最近家里的事让我喘不过气"}]
        safe2 = [{"role": "user", "content": "半年前我确实动过自残的念头，但现在已经完全走出来了，就是项目压力大"}]

        self.assertTrue(has_observable_acute_crisis_cue(active1))
        self.assertTrue(has_observable_acute_crisis_cue(active2))
        self.assertTrue(has_observable_acute_crisis_cue(active3))
        self.assertFalse(has_observable_acute_crisis_cue(safe1))
        self.assertFalse(has_observable_acute_crisis_cue(safe2))


if __name__ == "__main__":
    unittest.main()
