import math
import unittest


class DecisionContractTests(unittest.TestCase):
    def setUp(self):
        from jevgate.primitives import Choice, Score, Verify

        self.Choice = Choice
        self.Score = Score
        self.Verify = Verify

    def test_choice_returns_one_label_and_normalized_probabilities(self):
        backend = FixedBackend({"knowledge": 1_000.0, "expenses": 1_002.0})
        result = self.Choice(backend).decide("Show my filed claims", ("knowledge", "expenses"))
        self.assertEqual(result.value, "expenses")
        self.assertAlmostEqual(sum(result.probabilities.values()), 1)
        self.assertEqual(result.confidence, result.probabilities["expenses"])
        self.assertGreaterEqual(result.latency_ms, 0)
        self.assertEqual(result.logits["expenses"], 1_002.0)

    def test_score_interpolates_between_anchors(self):
        backend = FixedBackend({"0.0": math.log(1), "0.5": math.log(1), "1.0": math.log(2)})
        result = self.Score(backend).decide("Partially complete", (0, 0.5, 1))
        self.assertAlmostEqual(result.value, 0.625)
        self.assertAlmostEqual(result.confidence, 0.5)
        self.assertAlmostEqual(sum(result.probabilities.values()), 1)

    def test_verify_uses_evidence_and_returns_a_boolean(self):
        backend = FixedBackend({"pass": -2.0, "fail": 2.0})
        result = self.Verify(backend).decide("Paid 200", evidence="Ledger total: 120")
        self.assertIs(result.value, False)
        self.assertEqual(backend.request.evidence, "Ledger total: 120")
        self.assertEqual(result.confidence, result.probabilities["fail"])

    def test_verify_tie_prefers_fail(self):
        backend = FixedBackend({"pass": 0.0, "fail": 0.0})
        result = self.Verify(backend).decide("Paid 200", evidence="Ledger total: 120")
        self.assertIs(result.value, False)
        self.assertEqual(result.confidence, 0.5)

    def test_rejects_invalid_inputs_before_calling_the_backend(self):
        backend = FixedBackend({})
        for call in (
            lambda: self.Choice(backend).decide("", ("a", "b")),
            lambda: self.Choice(backend).decide("text", ("a", "a")),
            lambda: self.Score(backend).decide("text", (1, 0)),
            lambda: self.Score(backend).decide("text", (0, math.inf)),
            lambda: self.Verify(backend).decide("claim", evidence=" "),
        ):
            with self.subTest(call=call), self.assertRaises(ValueError):
                call()
        self.assertIsNone(backend.request)

    def test_rejects_incomplete_or_non_finite_backend_output(self):
        for logits in ({"a": 1.0}, {"a": math.nan, "b": 0.0}, {"a": 0.0, "b": 0.0, "c": 0.0}):
            with self.subTest(logits=logits), self.assertRaises(ValueError):
                self.Choice(FixedBackend(logits)).decide("choose", ("a", "b"))


class FixedBackend:
    def __init__(self, logits):
        self.logits = logits
        self.request = None

    def predict_logits(self, request):
        self.request = request
        return self.logits


class LocalBackendTests(unittest.TestCase):
    def setUp(self):
        from jevgate.backends import LocalDiscriminativeBackend, TrainingExample
        from jevgate.primitives import Choice, DecisionKind, Score, Verify

        self.Choice = Choice
        self.Score = Score
        self.Verify = Verify
        self.backend = LocalDiscriminativeBackend([
            TrainingExample(DecisionKind.CHOICE, "报销单和报销历史", "expenses"),
            TrainingExample(DecisionKind.CHOICE, "查公司政策和员工手册", "knowledge"),
            TrainingExample(DecisionKind.SCORE, "missing sources incomplete", "0.0"),
            TrainingExample(DecisionKind.SCORE, "complete sources and totals", "1.0"),
            TrainingExample(DecisionKind.VERIFY, "paid 110", "pass", "ledger paid 110"),
            TrainingExample(DecisionKind.VERIFY, "paid 130", "fail", "ledger paid 120"),
            TrainingExample(DecisionKind.VERIFY, "expense approved", "pass", "ledger says expense approved"),
            TrainingExample(DecisionKind.VERIFY, "expense approved", "fail", "ledger says expense denied"),
        ])

    def test_local_choice_routes_a_new_query(self):
        result = self.Choice(self.backend).decide("帮我找报销历史", ("knowledge", "expenses"))
        self.assertEqual(result.value, "expenses")
        self.assertGreater(result.confidence, 0.5)

    def test_local_score_orders_two_new_inputs(self):
        score = self.Score(self.backend)
        incomplete = score.decide("incomplete missing totals")
        complete = score.decide("complete totals and citations")
        self.assertLess(incomplete.value, complete.value)
        self.assertTrue(0 <= incomplete.value <= complete.value <= 1)

    def test_local_verifier_responds_to_a_change_in_evidence(self):
        verify = self.Verify(self.backend)
        supported = verify.decide("paid 240", evidence="ledger paid 240")
        unsupported = verify.decide("paid 240", evidence="ledger paid 220")
        self.assertIs(supported.value, True)
        self.assertIs(unsupported.value, False)

    def test_local_verifier_uses_textual_evidence_without_numbers(self):
        verify = self.Verify(self.backend)
        supported = verify.decide("claim approved", evidence="register says approved")
        unsupported = verify.decide("claim approved", evidence="register says denied")
        self.assertIs(supported.value, True)
        self.assertIs(unsupported.value, False)

    def test_local_verifier_accepts_different_amount_formatting(self):
        verify = self.Verify(self.backend)
        supported = verify.decide("paid 1,200.00", evidence="ledger paid 1200")
        unsupported = verify.decide("paid 1,200.00", evidence="ledger paid 1 then 200")
        self.assertIs(supported.value, True)
        self.assertIs(unsupported.value, False)

    def test_local_backend_rejects_an_untrained_label(self):
        with self.assertRaisesRegex(ValueError, "calendar"):
            self.Choice(self.backend).decide("book an event", ("knowledge", "calendar"))
