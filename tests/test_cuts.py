import unittest
from itertools import combinations

import numpy as np

from pco.capacity_cuts import CapacityCuts
from pco.joint_cuts import JointCuts
from pco.model import Instance
from pco.thresholds import prepare_lowdim
from pco.validation import LineEvaluator


class CutTests(unittest.TestCase):
    def check_rows(self, ins, cuts, z, y):
        self.assertTrue(cuts)
        checker = LineEvaluator(ins)
        for cut in cuts:
            lhs = sum(a * y[n] for n, a in cut["y"].items()) + sum(
                a * z[j] for j, a in cut["z"].items()
            )
            self.assertGreater(lhs, cut["rhs"])
        for line in combinations(range(ins.J), ins.M):
            purchases = checker.evaluate(line)["purchases"]
            for cut in cuts:
                lhs = sum(a * purchases[n] for n, a in cut["y"].items())
                lhs += sum(a for j, a in cut["z"].items() if j in line)
                self.assertLessEqual(lhs, cut["rhs"])

    def test_capacity(self):
        levels = (3, 2, 1, 1)
        Q = np.vstack((np.eye(7)[[0, 3, 5, 6]], [-1, 1, 0, -1, 1, 0, 0], [-1, 0, 1, 1, -1, 0, 0]))
        u = np.array([-0.1, 1.3, 1.3, -0.1, -10.1, -0.1, -0.1])
        ins = Instance("positions", levels, 3, Q, (Q @ u)[None, :])
        z = np.array([1, 0, 0.5, 1, 0.5, 0])
        y = np.array([0.5])
        cuts = CapacityCuts(ins, prepare_lowdim(ins)).separate(z, y)
        self.check_rows(ins, cuts, z, y)

    def test_joint_prices(self):
        responses = np.full((3, 6), -1.0)
        for n, pair in enumerate(combinations(range(3), 2)):
            responses[n, list(pair)] = 1.0
        ins = Instance("joint", (6,), 3, np.eye(6), responses)
        pool = JointCuts(ins)
        for n, u in enumerate(responses):
            scenario = dict(
                kind="exact_utility",
                customer=n,
                utility=u.tolist(),
                instance_sha256=ins.digest(),
                full_catalog=True,
            )
            pool.add_witness(n, np.flatnonzero(u >= 0), scenario)
        z = np.full(6, 0.5)
        y = np.ones(3)
        cuts = pool.separate(z, y)
        self.check_rows(ins, cuts, z, y)


if __name__ == "__main__":
    unittest.main()
