import unittest

from benchmarks.plots import pareto_frontier


class ParetoFrontierTests(unittest.TestCase):
    def test_removes_dominated_points_and_duplicate_coordinates(self):
        points = [(1.0, 0.85), (0.0, 0.70), (0.0, 0.80), (0.3, 0.81),
                  (0.3, 0.81), (0.5, 0.81), (0.8, 0.84)]
        self.assertEqual(
            pareto_frontier(points),
            [(0.0, 0.80), (0.3, 0.81), (0.8, 0.84), (1.0, 0.85)],
        )
