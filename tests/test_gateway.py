import unittest

from jevgate.calibration import CalibrationExample, TemperatureScaler
from jevgate.gateway import DecisionGateway, ThresholdPolicy
from jevgate.judge import JudgeError, LLMJudgeBackend
from jevgate.primitives import Choice, DecisionKind, Verify


class FixedBackend:
    def __init__(self, logits):
        self.logits = logits
        self.requests = []

    def predict_logits(self, request):
        self.requests.append(request)
        return self.logits


class CalibrationTests(unittest.TestCase):
    def test_temperature_changes_confidence_but_preserves_label_order(self):
        logits = {"expenses": 4.0, "knowledge": 0.0}
        raw = TemperatureScaler().probabilities(logits)
        softened = TemperatureScaler(2).probabilities(logits)
        self.assertLess(softened["expenses"], raw["expenses"])
        self.assertGreater(softened["expenses"], softened["knowledge"])
        self.assertAlmostEqual(sum(softened.values()), 1)

    def test_probability_rounding_cannot_change_the_winning_label(self):
        scaler = TemperatureScaler(20)
        choice_backend = FixedBackend({"expenses": 0.0, "knowledge": 1e-16})
        verify_backend = FixedBackend({"fail": 0.0, "pass": 1e-16})
        choice = Choice(choice_backend, scaler=scaler).decide("policy", ("expenses", "knowledge"))
        verify = Verify(verify_backend, scaler=scaler).decide("paid 20", evidence="paid 20")
        self.assertEqual(choice.value, "knowledge")
        self.assertIs(verify.value, True)

    def test_fit_uses_gold_labels_to_match_empirical_confidence(self):
        logits = {"expenses": 4.0, "knowledge": 0.0}
        examples = [
            CalibrationExample(logits, label)
            for label in ["expenses"] * 3 + ["knowledge"]
        ]
        scaler = TemperatureScaler.fit(examples)
        self.assertGreater(scaler.temperature, 1)
        self.assertAlmostEqual(scaler.probabilities(logits)["expenses"], 0.75, places=6)

    def test_fit_can_sharpen_underconfident_predictions(self):
        logits = {"expenses": 0.2, "knowledge": 0.0}
        examples = [
            CalibrationExample(logits, label)
            for label in ["expenses"] * 3 + ["knowledge"]
        ]
        scaler = TemperatureScaler.fit(examples)
        self.assertLess(scaler.temperature, 1)
        self.assertAlmostEqual(scaler.probabilities(logits)["expenses"], 0.75, places=6)

    def test_rejects_empty_calibration_and_invalid_temperature_or_label(self):
        for temperature in (0, -1, float("inf"), float("nan")):
            with self.subTest(temperature=temperature), self.assertRaises(ValueError):
                TemperatureScaler(temperature)
        with self.assertRaises(ValueError):
            TemperatureScaler.fit([])
        with self.assertRaises(ValueError):
            TemperatureScaler.fit([CalibrationExample({"a": 1, "b": 0}, "c")])


class GatewayTests(unittest.TestCase):
    def setUp(self):
        self.fast = FixedBackend({"expenses": 4.0, "knowledge": 0.0})
        self.slow = FixedBackend({"expenses": 0.0, "knowledge": 3.0})
        self.options = ("expenses", "knowledge")

    def test_high_confidence_never_calls_the_judge(self):
        gateway = DecisionGateway(self.fast, LLMJudgeBackend(mock_backend=self.slow))
        routed = gateway.choice("Show my claims", self.options)
        self.assertFalse(routed.escalated)
        self.assertIsNone(routed.system2)
        self.assertIs(routed.decision, routed.system1)
        self.assertEqual(routed.decision.value, "expenses")
        self.assertEqual(len(self.fast.requests), 1)
        self.assertEqual(len(self.slow.requests), 0)
        self.assertGreaterEqual(routed.latency_ms, routed.system1.latency_ms)

    def test_routing_uses_calibrated_confidence_and_returns_the_judge_result(self):
        gateway = DecisionGateway(
            self.fast,
            LLMJudgeBackend(mock_backend=self.slow),
            scalers={DecisionKind.CHOICE: TemperatureScaler(4)},
        )
        routed = gateway.choice("Show the reimbursement policy", self.options)
        self.assertTrue(routed.escalated)
        self.assertLess(routed.system1.confidence, routed.threshold)
        self.assertEqual(routed.system1.logits["expenses"], 4.0)
        self.assertEqual(routed.system1.value, "expenses")
        self.assertEqual(routed.decision.value, "knowledge")
        self.assertIs(routed.decision, routed.system2)
        self.assertEqual(self.fast.requests, self.slow.requests)

    def test_per_kind_policy_and_per_request_override(self):
        gateway = DecisionGateway(
            self.fast, self.slow,
            policy=ThresholdPolicy(default=0.5, per_kind={DecisionKind.CHOICE: 0.99}),
        )
        self.assertTrue(gateway.choice("claim", self.options).escalated)
        self.assertFalse(gateway.choice("claim", self.options, threshold=0.5).escalated)
        with self.assertRaises(ValueError):
            gateway.choice("claim", self.options, threshold=1.1)

    def test_exact_threshold_stays_local(self):
        fast = FixedBackend({"expenses": 0, "knowledge": 0})
        gateway = DecisionGateway(fast, self.slow, policy=ThresholdPolicy(default=0.5))
        self.assertFalse(gateway.choice("claim", self.options).escalated)

    def test_judge_failure_propagates_without_returning_the_provisional_result(self):
        class UnavailableJudge:
            def predict_logits(self, request):
                raise JudgeError("Unavailable")

        gateway = DecisionGateway(self.fast, UnavailableJudge())
        with self.assertRaises(JudgeError):
            gateway.choice("claim", self.options, threshold=0.99)

    def test_score_and_verifier_share_the_routing_policy(self):
        fast = FixedBackend({"0.0": 0.0, "1.0": 0.0})
        judge = FixedBackend({"0.0": 0.0, "1.0": 3.0})
        score = DecisionGateway(fast, judge).score("includes evidence")
        self.assertTrue(score.escalated)
        self.assertAlmostEqual(score.system1.value, 0.5)
        self.assertGreater(score.decision.value, 0.9)

        fast = FixedBackend({"fail": 0.0, "pass": 0.3})
        judge = FixedBackend({"fail": 3.0, "pass": 0.0})
        verify = DecisionGateway(fast, judge).verify("paid 240", evidence="ledger paid 220")
        self.assertTrue(verify.escalated)
        self.assertIs(verify.decision.value, False)
        self.assertEqual(judge.requests[0].evidence, "ledger paid 220")
