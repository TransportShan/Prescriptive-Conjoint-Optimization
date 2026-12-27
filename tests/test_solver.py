import unittest
from itertools import combinations
from unittest.mock import patch

import numpy as np

from pco import solve
from pco.api import relative_gap
from pco.benchmark import read_cases, read_panels
from pco.model import Instance
from pco.validation import LineEvaluator


class SurveyTests(unittest.TestCase):
    def test_questionnaires(self):
        panels = read_panels()
        cases = read_cases()
        self.assertEqual(len(cases), 2160)
        self.assertEqual(len({c.case_id for c in cases}), 2160)
        for case in cases:
            Q, R, levels, M = case.inputs(panels)
            self.assertEqual(Q.shape, (case.K, sum(levels)))
            self.assertEqual(R.shape, (case.N, case.K))
            self.assertEqual(M, case.M)
            self.assertEqual(case.route == "pairs", M == 2)
            self.assertEqual(case.route == "hybrid", case.slot_seconds > 0)

    def test_relative_gap(self):
        self.assertEqual(relative_gap(0.0, 0.0), 0.0)
        self.assertEqual(relative_gap(0.0, 0.5), 1.0)
        self.assertAlmostEqual(relative_gap(0.6, 0.8), 0.25)

    def test_pair_with_opposite_projections(self):
        Q = [[1, 1, 0], [0, 0, 1]]
        R = [[0, -1], [2, -1], [-1, -1]]
        result = solve(Q, R, (3,), 2)
        self.assertEqual(result["selected"], [0, 1])
        self.assertEqual(result["purchases"], [True, True, False])
        self.assertEqual(result["gap"], 0.0)

    def test_zero_share(self):
        result = solve(np.eye(3), [[-1, -2, -3]], (3,), 2)
        self.assertEqual(result["buyers"], 0)
        self.assertEqual(result["upper_bound"], 0.0)
        self.assertTrue(result["closed"])

    def test_distinct_products(self):
        ins = Instance("two", (3,), 2, np.eye(3), [[1, 2, 3]])
        with self.assertRaises(ValueError):
            LineEvaluator(ins).evaluate([1, 1])

    def test_three_product_support(self):
        Q, R, levels = read_panels()
        ins = Instance("subset", levels, 3, Q[:29], R[8, :30, :29])
        checker = LineEvaluator(ins)
        triples = combinations((1, 9, 117, 405, 1785), 3)
        accepted = [ids for ids in triples if checker.evaluate(ids)["purchases"][15]]
        self.assertEqual(accepted, [(9, 117, 405)])

    def test_time_limit_without_a_line(self):
        result = solve(np.eye(3), [[-1, -1, -1]], (3,), 2, time_limit=1e-9)
        self.assertIsNone(result["selected"])
        self.assertFalse(result["closed"])
        self.assertEqual(result["upper_bound"], 1.0)


class OptimizationTests(unittest.TestCase):
    def test_four_products_together(self):
        Q = np.array([[1, 1, 1, 1, 0], [0, 0, 0, 0, 1]])
        R = np.array([[0, -1], [1, -1], [-1, -1], [0, -1]])
        for route in ("lbbd", "hybrid"):
            with self.subTest(route=route):
                result = solve(Q, R, (5,), 4, time_limit=30, route=route)
                self.assertEqual(result["buyers"], 3)
                self.assertEqual(result["selected"], [0, 1, 2, 3])
                self.assertTrue(result["closed"])

    def test_shared_product_line(self):
        Q = np.eye(6)
        R = np.full((15, 6), -1.0)
        for n, pair in enumerate(combinations(range(6), 2)):
            R[n, list(pair)] = 1.0
        ins = Instance("pairs", (6,), 3, Q, R)
        checker = LineEvaluator(ins)
        optimum = max(
            checker.evaluate(ids)["customers_bought"] for ids in combinations(range(6), 3)
        )
        self.assertEqual(optimum, 12)
        for route in ("lbbd", "hybrid"):
            result = solve(Q, R, (6,), 3, route=route, time_limit=30)
            self.assertEqual(result["buyers"], optimum)
            self.assertTrue(result["closed"])

    def test_slot_line_and_bound_reach_master(self):
        Q = np.eye(4)
        R = [[1, -1, -1, -1], [-1, -1, -1, 1], [-1, -1, -1, -1]]
        ins = Instance("warm", (4,), 3, Q, R)
        check = LineEvaluator(ins).evaluate([0, 1, 2])
        partial = dict(seconds=0.1, status=9, validation=check, upper_bound=0.8)
        from pco.catalog import solve_catalog

        with (
            patch("pco.slots.initialize", return_value=partial),
            patch("pco.api.solve_catalog", wraps=solve_catalog) as master,
        ):
            result = solve(Q, R, (4,), 3, time_limit=30, route="hybrid", slot_seconds=1)
        options = master.call_args.args[2]
        self.assertEqual(options["initial_selected"], [0, 1, 2])
        self.assertEqual(options["initial_upper_bound"], 0.8)
        self.assertTrue(result["closed"])
        self.assertEqual(result["buyers"], 2)


if __name__ == "__main__":
    unittest.main()
