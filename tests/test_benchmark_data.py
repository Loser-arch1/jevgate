import unittest
from collections import Counter
from dataclasses import replace

from benchmarks.dataset import audit_cases, load_cases


class BenchmarkDataTests(unittest.TestCase):
    def test_load_has_a_held_out_test_set_and_all_four_slices(self):
        cases = load_cases()
        support = Counter((case.split, case.slice) for case in cases)
        self.assertEqual(sum(case.split == "test" for case in cases), 432)
        for split in ("train", "calibration", "test"):
            for name in ("routing", "boundary", "verification", "adversarial"):
                self.assertGreater(support[split, name], 0)

    def test_detects_duplicate_inputs_and_shared_synthetic_families(self):
        cases = load_cases()
        route = next(row for row in cases if row.source == "clinc150")
        with self.assertRaisesRegex(ValueError, "Duplicate decision input"):
            audit_cases([*cases, replace(route, id="another-id")])
        row = next(row for row in cases if row.split == "test" and row.slice == "boundary")
        with self.assertRaisesRegex(ValueError, "Synthetic group spans"):
            audit_cases([*cases, replace(row, id="another-id", split="train", text="New wording")])

    def test_verification_counterexamples_pair_inputs_within_one_split(self):
        cases = load_cases()
        pair = [row for row in cases if row.id.startswith("verify-test-01-01-")]
        self.assertEqual({(row.slice, row.gold) for row in pair}, {
            ("verification", "pass"), ("verification", "fail"),
            ("adversarial", "pass"), ("adversarial", "fail"),
        })
        self.assertEqual(len({row.group for row in pair}), 1)
        self.assertTrue(all(row.evidence for row in pair))
