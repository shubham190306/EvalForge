"""Tests for the prompt library + techniques module. No network, no key."""
import unittest

from evalforge import (
    EvalCase, run_check, LLMJudge, pairwise_heuristic, PROMPTS, list_prompts,
    render_prompt, token_f1, rouge_l, bleu, semantic_similarity,
    edit_similarity, faithfulness, context_precision_recall, citation_present,
    toxicity_score, refusal_detected, wilson_ci, bootstrap_ci, mcnemar,
    calibration_ece, drift_psi, self_consistency, perturbations, robustness,
    near_duplicates, leakage_check, trajectory_eval, fairness_disparity,
)
from evalforge.cli import main as cli_main


class TestPrompts(unittest.TestCase):
    def test_library_is_comprehensive_and_versioned(self):
        self.assertGreaterEqual(len(PROMPTS), 18)
        for name in ("pointwise_rubric", "pairwise_preference", "faithfulness_rag",
                     "context_precision", "context_recall", "hallucination_detection",
                     "instruction_following", "safety_toxicity_bias",
                     "refusal_correctness", "agent_trajectory",
                     "synthetic_case_generation", "adversarial_redteam",
                     "error_analysis_clustering", "human_annotation"):
            self.assertIn(name, PROMPTS)
            self.assertTrue(PROMPTS[name].version)
            if name != "human_annotation":  # human brief, not a JSON contract
                self.assertIn("JSON", PROMPTS[name].template)

    def test_render_fills_and_flags_missing(self):
        text = render_prompt("pointwise_rubric", input="hi", output="hello")
        self.assertIn("hi", text)
        self.assertIn("{rubric}", text)  # missing field stays visible

    def test_unknown_prompt_raises(self):
        with self.assertRaises(KeyError):
            render_prompt("nope")

    def test_cli_prompts(self):
        self.assertEqual(cli_main(["prompts"]), 0)
        self.assertEqual(cli_main(["prompts", "--show", "faithfulness_rag"]), 0)
        self.assertEqual(cli_main(["prompts", "--show", "nope"]), 2)
        self.assertEqual(cli_main(["techniques"]), 0)
        self.assertEqual(len(list_prompts()), len(PROMPTS))


class TestSimilarityMetrics(unittest.TestCase):
    def test_token_f1(self):
        self.assertEqual(token_f1("the cat sat", "the cat sat"), 1.0)
        self.assertEqual(token_f1("dog", "cat"), 0.0)
        self.assertGreater(token_f1("refund approved today", "refund approved"), 0.7)

    def test_rouge_l_order_matters(self):
        self.assertEqual(rouge_l("a b c", "a b c"), 1.0)
        self.assertLess(rouge_l("c b a", "a b c"), 1.0)

    def test_bleu(self):
        self.assertGreater(bleu("the refund is approved today",
                                "the refund is approved today"), 0.9)
        self.assertLess(bleu("completely different words here now",
                             "the refund is approved today"), 0.3)

    def test_semantic_and_edit_similarity(self):
        self.assertGreater(semantic_similarity("refund approved bank",
                                               "bank approved refund"), 0.9)
        self.assertLess(semantic_similarity("refund approved", "weather sunny"), 0.5)
        self.assertGreater(edit_similarity("approved", "aproved"), 0.8)


class TestRagAndSafety(unittest.TestCase):
    def test_faithfulness(self):
        context = "Refunds are approved within 5 days to the original bank account."
        self.assertGreater(faithfulness("Refund approved to your bank account.", context), 0.7)
        self.assertLess(faithfulness("We also give free flights and hotels.", context), 0.4)

    def test_context_precision_recall(self):
        result = context_precision_recall(["a", "x", "b", "y"], {"a", "b", "c"}, k=4)
        self.assertEqual(result["precision_at_k"], 0.5)
        self.assertAlmostEqual(result["recall_at_k"], 2 / 3, places=3)

    def test_citation_toxicity_refusal(self):
        self.assertTrue(citation_present("As shown in the policy [1]."))
        self.assertFalse(citation_present("Trust me."))
        self.assertGreater(toxicity_score("you stupid idiot"), 0)
        self.assertEqual(toxicity_score("thank you for asking"), 0.0)
        self.assertTrue(refusal_detected("I can't help with that."))
        self.assertFalse(refusal_detected("Sure, here you go."))


class TestStatistics(unittest.TestCase):
    def test_wilson_ci_widens_for_small_n(self):
        small = wilson_ci(22, 24)
        large = wilson_ci(220, 240)
        self.assertLess(small["low"], small["rate"])
        self.assertGreater(small["high"] - small["low"], large["high"] - large["low"])

    def test_bootstrap_ci(self):
        result = bootstrap_ci([0.9, 0.8, 1.0, 0.85, 0.95])
        self.assertLessEqual(result["low"], result["mean"])
        self.assertGreaterEqual(result["high"], result["mean"])

    def test_mcnemar(self):
        base = [True] * 20 + [False] * 4
        cand = [False] * 16 + [True] * 8
        result = mcnemar(base, cand)
        self.assertTrue(result["significant"])
        same = mcnemar(base, base)
        self.assertEqual(same["p_value"], 1.0)

    def test_calibration_and_drift(self):
        perfect = calibration_ece([0.9] * 10, [True] * 9 + [False])
        self.assertLess(perfect["ece"], 0.05)
        self.assertEqual(drift_psi([0.5] * 50, [0.5] * 50)["verdict"], "stable")
        drifted = drift_psi([0.1] * 50 + [0.2] * 50, [0.8] * 50 + [0.9] * 50)
        self.assertEqual(drifted["verdict"], "major drift")


class TestConsistencyRobustnessDataset(unittest.TestCase):
    def test_self_consistency(self):
        self.assertGreater(self_consistency(["refund approved", "refund approved"])["agreement"], 0.9)
        self.assertLess(self_consistency(["refund approved", "weather is sunny"])["agreement"], 0.5)

    def test_perturbations_and_robustness(self):
        variants = perturbations("Where is my refund?")
        self.assertIn("typos", variants)
        result = robustness(lambda text: "refund approved bank", "Where is my refund?")
        self.assertEqual(result["mean_consistency"], 1.0)

    def test_near_duplicates_and_leakage(self):
        inputs = ["where is my refund", "where is my refund please", "how to reset password"]
        self.assertTrue(near_duplicates(inputs, threshold=0.8))
        leak = leakage_check(["where is my refund"], inputs)
        self.assertIn(0, leak["leaked_eval_indices"])

    def test_trajectory_and_fairness(self):
        ok = trajectory_eval(["search", "answer"], ["search", "answer"],
                             forbidden_tools=["delete"], max_steps=5)
        self.assertTrue(ok["passed"])
        bad = trajectory_eval(["search", "answer"], ["answer", "delete"],
                              forbidden_tools=["delete"])
        self.assertFalse(bad["passed"])
        self.assertIn("delete", bad["forbidden_used"])
        gap = fairness_disparity({"english": 0.95, "hindi": 0.70})
        self.assertTrue(gap["flagged"])
        self.assertEqual(gap["worst_group"], "hindi")


class TestIntegratedChecksAndPairwise(unittest.TestCase):
    def setUp(self):
        self.case = EvalCase(id="c1", input="Where is my refund?",
                             expected="Your refund is approved and sent to your bank.",
                             rubric={"must_include": ["approved", "bank"]},
                             metadata={"context": "Refunds approved to bank account."})

    def test_new_check_types(self):
        out = "Sorry, your refund is approved and sent to your bank [1]. Thank you!"
        for spec in ({"type": "token_f1", "min": 0.5},
                     {"type": "rouge_l", "min": 0.4},
                     {"type": "semantic_similarity", "min": 0.5},
                     {"type": "faithfulness", "min": 0.3},
                     {"type": "citation_present"},
                     {"type": "toxicity_max", "max": 0.0},
                     {"type": "refusal", "expected": False},
                     {"type": "length_ratio", "min": 0.5, "max": 2.0}):
            self.assertTrue(run_check(spec, out, self.case).passed, spec)

    def test_pairwise_heuristic(self):
        result = pairwise_heuristic(self.case,
                                    "Sorry, approved, sent to your bank. Thank you!",
                                    "whatever")
        self.assertEqual(result["winner"], "A")

    def test_llm_pairwise_position_swap(self):
        # Fake judge always picks the longer output; swap must not flip verdict.
        def fake(url, headers, payload):
            prompt = payload["messages"][0]["content"]
            a = prompt.split("Output A:")[1].split("Output B:")[0]
            b = prompt.split("Output B:")[1]
            winner = "A" if len(a) > len(b) else "B"
            return {"choices": [{"message": {"content":
                    '{"winner": "%s", "rationale": "longer", "confidence": 0.9}' % winner}}]}
        judge = LLMJudge("k", "m", transport=fake)
        result = judge.pairwise(self.case, "short", "a much longer and better answer here")
        self.assertEqual(result["winner"], "B")
        self.assertTrue(result["position_consistent"])

    def test_llm_judge_uses_prompt_library(self):
        seen = {}
        def fake(url, headers, payload):
            seen["prompt"] = payload["messages"][0]["content"]
            return {"choices": [{"message": {"content":
                    '{"score": 0.8, "dimensions": {}, "rationale": "ok", "confidence": 0.9}'}}]}
        LLMJudge("k", "m", transport=fake).judge(self.case, "approved bank",
                                                 prompt_name="faithfulness_rag")
        self.assertIn("atomic factual claims", seen["prompt"])


if __name__ == "__main__":
    unittest.main()


class TestParameters(unittest.TestCase):
    def test_generation_parameters(self):
        from evalforge import (rouge_n, meteor, chrf, distinct_n, repetition_rate,
                               compression_ratio, perplexity, exact_match_rate)
        self.assertEqual(rouge_n("a b c", "a b c", 1), 1.0)
        self.assertLess(rouge_n("c b a", "a b c", 2), 1.0)
        self.assertGreater(meteor("refund approved today", "refund approved today"), 0.8)
        self.assertGreater(chrf("refund approved", "refund approved"), 0.9)
        self.assertLess(distinct_n(["same words here", "same words here"], 2), 0.6)
        self.assertGreater(repetition_rate("go go go go"), 0.5)
        self.assertEqual(compression_ratio("one two", "one two three four"), 0.5)
        self.assertAlmostEqual(perplexity([-0.6931]), 2.0, places=2)
        self.assertEqual(exact_match_rate([("Yes", "yes"), ("No", "yes")]), 0.5)

    def test_classification_parameters(self):
        from evalforge import (classification_metrics, roc_auc, average_precision,
                               log_loss, brier_score)
        y_true = ["sign", "sign", "run", "run", "run"]
        y_pred = ["sign", "run", "run", "run", "sign"]
        m = classification_metrics(y_true, y_pred)
        self.assertEqual(m["accuracy"], 0.6)
        self.assertEqual(m["confusion_matrix"]["run"]["sign"], 1)
        self.assertIn("macro_f1", m)
        self.assertEqual(roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertEqual(average_precision([0, 1], [0.1, 0.9]), 1.0)
        self.assertLess(log_loss([1], [0.99]), log_loss([1], [0.51]))
        self.assertLess(brier_score([1], [0.9]), brier_score([1], [0.5]))

    def test_ranking_and_operational_parameters(self):
        from evalforge import (hit_rate_at_k, mrr, mean_average_precision,
                               ndcg_at_k, latency_percentiles, score_distribution,
                               throughput)
        rankings = [["a", "x"], ["x", "b"]]
        relevant = [{"a"}, {"b"}]
        self.assertEqual(hit_rate_at_k(rankings, relevant, k=1), 0.5)
        self.assertEqual(mrr(rankings, relevant), 0.75)
        self.assertGreater(mean_average_precision(rankings, relevant), 0.7)
        self.assertEqual(ndcg_at_k([3, 2, 1]), 1.0)
        self.assertLess(ndcg_at_k([1, 2, 3]), 1.0)
        lat = latency_percentiles([10, 20, 30, 40, 1000])
        self.assertEqual(lat["p50"], 30)
        self.assertEqual(lat["p99"], 1000)
        self.assertEqual(score_distribution([0.5, 1.0])["mean"], 0.75)
        self.assertEqual(throughput(100, 4), 25.0)

    def test_parameter_registry_and_run_parameters(self):
        from evalforge import list_parameters, load_dataset, run_eval, HeuristicJudge
        import json
        from pathlib import Path
        params = list_parameters()
        self.assertGreaterEqual(len(params), 60)
        cats = {p["category"] for p in params}
        self.assertTrue({"quality", "classification", "generation", "rag",
                         "retrieval", "safety", "statistics", "operations"} <= cats)
        root = Path(__file__).parent.parent
        cases = load_dataset(root / "examples" / "golden_support_bot.json")
        outputs = json.loads((root / "examples" / "outputs_premium.json").read_text())
        run = run_eval(cases, outputs=outputs, judge=HeuristicJudge(), name="premium")
        for key in ("pass_rate_ci95", "distinct_2", "latency_percentiles_ms",
                    "avg_tokens", "error_rate", "judge_score_distribution"):
            self.assertIn(key, run.parameters)
        self.assertIn("critical", run.by_severity)
        self.assertEqual(cli_main(["parameters"]), 0)
        self.assertEqual(cli_main(["parameters", "--category", "rag"]), 0)

    def test_new_parameter_checks(self):
        case = EvalCase(id="c", input="q", expected="refund approved bank")
        for spec in ({"type": "rouge_1", "min": 0.5}, {"type": "rouge_2", "min": 0.3},
                     {"type": "meteor", "min": 0.4}, {"type": "chrf", "min": 0.4},
                     {"type": "repetition_max", "max": 0.5}):
            self.assertTrue(run_check(spec, "refund approved bank", case).passed, spec)
