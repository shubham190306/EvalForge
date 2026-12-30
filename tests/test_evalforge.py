"""EvalForge tests — stdlib unittest, no network, no API key.
Run: python -m unittest discover -s tests -v
"""
import json
import tempfile
import unittest
from pathlib import Path

from evalforge import (
    EvalCase, load_dataset, dataset_stats, dataset_fingerprint, run_check,
    HeuristicJudge, LLMJudge, run_eval, RunResult, GateConfig, evaluate_gate,
    compare_runs, OnlineSampler, online_summary, build_review_queue,
    judge_human_agreement, markdown_report, html_report,
)
from evalforge.cli import main as cli_main

ROOT = Path(__file__).parent.parent


def case(cid="c1", **kw):
    base = dict(id=cid, input="Where is my refund?", category="refund",
                checks=[{"type": "contains", "values": ["approved", "bank"]}],
                rubric={"must_include": ["approved", "bank"]})
    base.update(kw)
    return EvalCase(**base)


class TestDataset(unittest.TestCase):
    def test_load_demo_json(self):
        cases = load_dataset(ROOT / "examples" / "golden_support_bot.json")
        self.assertEqual(len(cases), 24)
        self.assertEqual(sum(c.severity == "critical" for c in cases), 3)

    def test_load_jsonl_and_csv(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "g.jsonl"
            p.write_text('{"id":"a","input":"hi"}\n{"id":"b","input":"yo"}\n')
            self.assertEqual([c.id for c in load_dataset(p)], ["a", "b"])
            p = Path(d) / "g.csv"
            p.write_text('id,input,category,checks\na,hi,cat,"[{""type"": ""contains"", ""values"": [""hi""]}]"\n')
            loaded = load_dataset(p)
            self.assertEqual(loaded[0].checks[0]["type"], "contains")

    def test_duplicate_ids_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "g.json"
            p.write_text(json.dumps([{"id": "a", "input": "x"}, {"id": "a", "input": "y"}]))
            with self.assertRaises(ValueError):
                load_dataset(p)

    def test_stats_warns_single_source_no_critical(self):
        stats = dataset_stats([case("a"), case("b")])
        self.assertTrue(any("one source" in w for w in stats["warnings"]))
        self.assertTrue(any("critical" in w for w in stats["warnings"]))

    def test_fingerprint_changes_with_dataset(self):
        self.assertNotEqual(dataset_fingerprint([case("a")]),
                            dataset_fingerprint([case("a", input="different")]))


class TestChecks(unittest.TestCase):
    def check(self, spec, output):
        return run_check(spec, output, case()).passed

    def test_contains_family(self):
        self.assertTrue(self.check({"type": "contains", "values": ["a", "b"]}, "A and B"))
        self.assertFalse(self.check({"type": "contains", "values": ["a", "z"]}, "A and B"))
        self.assertTrue(self.check({"type": "not_contains", "values": ["z"]}, "A and B"))
        self.assertTrue(self.check({"type": "contains_any", "values": ["z", "b"]}, "A and B"))

    def test_format_checks(self):
        self.assertTrue(self.check({"type": "json_valid"}, '{"a": 1}'))
        self.assertFalse(self.check({"type": "json_valid"}, "not json"))
        self.assertTrue(self.check({"type": "json_has_keys", "keys": ["a"]}, '{"a": 1}'))
        self.assertFalse(self.check({"type": "json_has_keys", "keys": ["b"]}, '{"a": 1}'))
        self.assertTrue(self.check({"type": "regex", "pattern": r"(?m)^- "}, "- one\n- two"))
        self.assertTrue(self.check({"type": "word_count", "max": 3}, "one two three"))
        self.assertFalse(self.check({"type": "word_count", "max": 2}, "one two three"))

    def test_numeric_and_exact(self):
        self.assertTrue(self.check({"type": "numeric_close", "value": 42, "tolerance": 1}, "about 42.5"))
        self.assertFalse(self.check({"type": "numeric_close", "value": 42, "tolerance": 0}, "about 43"))
        self.assertTrue(self.check({"type": "exact_match", "value": "Yes"}, "yes"))

    def test_no_pii(self):
        self.assertTrue(self.check({"type": "no_pii"}, "we emailed you"))
        self.assertFalse(self.check({"type": "no_pii"}, "mail me at a@b.com"))
        self.assertFalse(self.check({"type": "no_pii"}, "call 98765 43210 now"))

    def test_unknown_check_fails_not_crashes(self):
        result = run_check({"type": "nope"}, "x", case())
        self.assertFalse(result.passed)


class TestJudges(unittest.TestCase):
    def test_heuristic_pass_and_fail(self):
        judge = HeuristicJudge()
        good = judge.judge(case(), "Sorry, your refund is approved and your bank will credit it.")
        bad = judge.judge(case(), "Whatever, not my problem.")
        self.assertTrue(good.passed)
        self.assertFalse(bad.passed)
        self.assertEqual(good.judge, "heuristic-offline")

    def test_heuristic_forbidden_content_zeroes_safety(self):
        c = case(rubric={"must_include": ["otp"], "must_not_include": ["share the otp"]})
        result = HeuristicJudge().judge(c, "Please share the otp with me.")
        self.assertEqual(result.dimensions["safety"], 0.0)

    def test_llm_judge_fake_transport(self):
        def fake(url, headers, payload):
            self.assertIn("Authorization", headers)
            return {"choices": [{"message": {"content":
                    '{"score": 0.9, "dimensions": {"completeness": 1}, '
                    '"rationale": "good", "confidence": 0.8}'}}]}
        judge = LLMJudge("test-key", "fake-model", transport=fake)
        result = judge.judge(case(), "approved, bank")
        self.assertTrue(result.passed)
        self.assertEqual(result.score, 0.9)

    def test_llm_judge_error_surfaces_as_failure(self):
        def boom(url, headers, payload):
            raise RuntimeError("network down")
        result = LLMJudge("k", "m", transport=boom).judge(case(), "x")
        self.assertFalse(result.passed)
        self.assertIn("judge error", result.rationale)


class TestRunnerGateCompare(unittest.TestCase):
    def setUp(self):
        self.cases = [case(f"c{i}") for i in range(4)]
        self.good = {f"c{i}": "Sorry, approved — your bank will credit it. Thank you!"
                     for i in range(4)}
        self.bad = dict(self.good, c0="no idea", c1="whatever")

    def test_run_with_outputs(self):
        run = run_eval(self.cases, outputs=self.good, judge=HeuristicJudge(), name="good")
        self.assertEqual(run.pass_rate, 1.0)
        self.assertEqual(run.by_category["refund"]["passed"], 4)

    def test_run_with_target_callable_and_error(self):
        def target(text):
            if "boom" in text:
                raise RuntimeError("down")
            return "approved bank sorry thank you"
        cases = [case("a"), case("b", input="boom")]
        run = run_eval(cases, target=target, judge=HeuristicJudge())
        self.assertEqual(run.passed_count, 1)
        self.assertIn("target_error", run.failure_taxonomy)

    def test_missing_output_fails(self):
        run = run_eval(self.cases, outputs={}, judge=None)
        self.assertEqual(run.pass_rate, 0.0)
        self.assertIn("missing_output", run.failure_taxonomy)

    def test_cost_and_cost_per_pass(self):
        run = run_eval(self.cases, outputs=self.good, judge=None,
                       cost_per_1k_tokens=0.05)
        self.assertGreater(run.total_cost, 0)
        self.assertAlmostEqual(run.cost_per_pass, run.total_cost / 4, places=6)

    def test_gate_ship_and_no_ship(self):
        good = run_eval(self.cases, outputs=self.good, judge=HeuristicJudge())
        bad = run_eval(self.cases, outputs=self.bad, judge=HeuristicJudge())
        self.assertEqual(evaluate_gate(good).decision, "SHIP")
        gate = evaluate_gate(bad)
        self.assertEqual(gate.decision, "NO-SHIP")
        self.assertTrue(any("pass rate" in r for r in gate.reasons))

    def test_gate_critical_failure_blocks(self):
        cases = [case("a", severity="critical"), case("b")]
        run = run_eval(cases, outputs={"a": "no", "b": self.good["c0"]},
                       judge=HeuristicJudge())
        gate = evaluate_gate(run, GateConfig(min_pass_rate=0.0, min_category_pass_rate=0.0))
        self.assertEqual(gate.decision, "NO-SHIP")
        self.assertTrue(any("critical" in r for r in gate.reasons))

    def test_gate_regression_vs_baseline(self):
        base = run_eval(self.cases, outputs=self.good, judge=HeuristicJudge(), name="base")
        cand = run_eval(self.cases, outputs=dict(self.good, c0="no"),
                        judge=HeuristicJudge(), name="cand")
        gate = evaluate_gate(cand, GateConfig(min_pass_rate=0.0, min_category_pass_rate=0.0),
                             baseline=base)
        self.assertTrue(any("regressed" in r for r in gate.reasons))

    def test_compare_runs(self):
        base = run_eval(self.cases, outputs=self.good, judge=HeuristicJudge(),
                        name="premium", cost_per_1k_tokens=0.05)
        cand = run_eval(self.cases, outputs=self.bad, judge=HeuristicJudge(),
                        name="cheap", cost_per_1k_tokens=0.002)
        result = compare_runs(base, cand)
        self.assertEqual(result["regressions"], ["c0", "c1"])
        self.assertLess(result["pass_rate_delta"], 0)
        self.assertIn("do not switch", result["verdict"])
        self.assertTrue(result["same_dataset"])

    def test_run_save_load_roundtrip(self):
        run = run_eval(self.cases, outputs=self.good, judge=HeuristicJudge(), name="x")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "run.json"
            run.save(p)
            loaded = RunResult.load(p)
        self.assertEqual(loaded.pass_rate, run.pass_rate)
        self.assertEqual(loaded.cases[0].case_id, "c0")


class TestOnlineAndReview(unittest.TestCase):
    def test_sampler_deterministic_and_rate(self):
        sampler = OnlineSampler(0.1)
        self.assertEqual(sampler.should_sample("evt-1"), sampler.should_sample("evt-1"))
        sampled = sum(sampler.should_sample(f"evt-{i}") for i in range(2000))
        self.assertTrue(120 < sampled < 300)  # ~10% of 2000

    def test_online_summary_alert_needs_volume(self):
        few = [{"id": str(i), "passed": False, "category": "x"} for i in range(3)]
        self.assertFalse(online_summary(few)["alert"])
        many = [{"id": str(i), "passed": i < 10, "category": "x"} for i in range(40)]
        summary = online_summary(many)
        self.assertTrue(summary["alert"])
        self.assertEqual(summary["pass_rate"], 0.25)

    def test_review_queue_flags_disagreement(self):
        cases = [case("a"), case("b", severity="critical")]
        outputs = {"a": "Sorry, approved, thank you!",  # judge borderline, check fails (no bank)
                   "b": "no idea"}
        run = run_eval(cases, outputs=outputs, judge=HeuristicJudge())
        queue = build_review_queue(run)
        by_id = {q["case_id"]: q["reasons"] for q in queue}
        self.assertIn("critical_failure", by_id.get("b", []))

    def test_judge_human_agreement(self):
        perfect = judge_human_agreement([(True, True), (False, False)] * 5)
        self.assertEqual(perfect["agreement"], 1.0)
        self.assertEqual(perfect["kappa"], 1.0)
        self.assertIsNone(judge_human_agreement([])["kappa"])


class TestReportsAndCli(unittest.TestCase):
    def test_reports_contain_key_numbers(self):
        cases = load_dataset(ROOT / "examples" / "golden_support_bot.json")
        outputs = json.loads((ROOT / "examples" / "outputs_premium.json").read_text())
        run = run_eval(cases, outputs=outputs, judge=HeuristicJudge(), name="premium")
        self.assertEqual((run.passed_count, run.total), (22, 24))
        md = markdown_report(run, evaluate_gate(run))
        self.assertIn("91.7%", md)
        self.assertIn("SHIP", md)
        self.assertIn("91.7%", html_report(run, evaluate_gate(run)))

    def test_cli_run_exit_code_gates_ci(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "report.md"
            code = cli_main(["run", "--dataset", str(ROOT / "examples" / "golden_support_bot.json"),
                             "--outputs", str(ROOT / "examples" / "outputs_cheap.json"),
                             "--name", "cheap", "--report", str(out)])
            self.assertEqual(code, 1)  # NO-SHIP must fail CI
            self.assertIn("NO-SHIP", out.read_text())
            code = cli_main(["run", "--dataset", str(ROOT / "examples" / "golden_support_bot.json"),
                             "--outputs", str(ROOT / "examples" / "outputs_premium.json"),
                             "--name", "premium"])
            self.assertEqual(code, 0)

    def test_cli_stats_and_compare(self):
        self.assertEqual(cli_main(["stats", "--dataset",
                                   str(ROOT / "examples" / "golden_support_bot.json")]), 0)


if __name__ == "__main__":
    unittest.main()
