import unittest

from benchmarks.metrics import Observation, describe, percentile, reliability
from benchmarks.mock_judge import record_evidence_supports
from benchmarks.run_experiments import run
from jevgate.backends import SemanticRouterBackend, TrainingExample
from jevgate.primitives import Choice, DecisionKind


class BenchmarkMetricTests(unittest.TestCase):
    def test_accuracy_macro_f1_cost_and_quantiles(self):
        rows = (
            Observation("a", "a", 0.7, 1.0, 0, False),
            Observation("a", "b", 0.8, 3.0, 10, True),
            Observation("b", "b", 1.0, 5.0, 30, True),
        )
        scores = describe(rows, baseline_tokens=80)
        self.assertAlmostEqual(scores["accuracy"], 2 / 3)
        self.assertAlmostEqual(scores["macro_f1"], 2 / 3)
        self.assertAlmostEqual(scores["cost_ratio"], 0.5)
        self.assertAlmostEqual(scores["token_savings"], 0.5)
        self.assertEqual(scores["p50_ms"], 3)
        self.assertAlmostEqual(scores["p99_ms"], 4.96)
        self.assertAlmostEqual(percentile([5, 1, 3], 0.25), 2)

    def test_bins_include_confidence_one_and_weight_by_example_count(self):
        rows = (
            Observation("a", "a", 0.51),
            Observation("a", "b", 0.59),
            Observation("b", "a", 1.0),
        )
        ece, bins = reliability(rows)
        self.assertAlmostEqual(ece, (2 * 0.05 + 1) / 3)
        self.assertEqual([point["count"] for point in bins], [2, 1])
        self.assertEqual(bins[-1]["confidence"], 1)


class SemanticBackendTests(unittest.TestCase):
    def test_cosine_router_uses_labeled_vector_examples(self):
        kind = DecisionKind.CHOICE
        backend = SemanticRouterBackend([
            TrainingExample(kind, "airline flight tickets", "travel"),
            TrainingExample(kind, "debit card replace", "card"),
        ])
        routed = Choice(backend).decide("replace the debit card please", ("travel", "card"))
        self.assertEqual(routed.value, "card")
        self.assertAlmostEqual(sum(routed.probabilities.values()), 1)

    def test_unknown_vocabulary_is_uniform(self):
        kind = DecisionKind.CHOICE
        backend = SemanticRouterBackend([
            TrainingExample(kind, "airline flight tickets", "travel"),
            TrainingExample(kind, "debit card replace", "card"),
        ])
        routed = Choice(backend).decide("zebra", ("travel", "card"))
        self.assertEqual(routed.probabilities, {"travel": 0.5, "card": 0.5})


class OfflineJudgeTests(unittest.TestCase):
    def test_number_must_match_the_cited_record(self):
        evidence = "EXP-100 | reimbursed=220 USD\nEXP-200 | reimbursed=240 USD"
        claim = "The reimbursement EXP-100 was 240 USD."
        self.assertIs(record_evidence_supports(claim, evidence), False)
        self.assertIs(record_evidence_supports(claim, evidence.replace("220", "240")), True)

    def test_status_is_compared_at_the_record(self):
        evidence = "ORD-10 | state=queued\nORD-11 | state=delivered"
        self.assertIs(record_evidence_supports("ORD-10 is queued.", evidence), True)
        self.assertIs(record_evidence_supports("ORD-10 is delivered.", evidence), False)


class BenchmarkIntegrationTests(unittest.TestCase):
    def test_threshold_replay_agrees_with_the_measured_gateway(self):
        summary, rows = run()
        self.assertGreaterEqual(len(rows), 300)
        hybrid = summary["strategies"]["hybrid"]
        replay = next(
            point for point in summary["sweep"]
            if point["calibration"] == "calibrated" and point["threshold"] == summary["threshold"]
        )
        for metric in ("accuracy", "macro_f1", "cost_ratio", "escalation_rate", "ece"):
            self.assertEqual(hybrid[metric], replay[metric])
        self.assertEqual(len({case["id"] for case in summary["errors"]}), 10)
