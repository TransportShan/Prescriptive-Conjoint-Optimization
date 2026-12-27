import time
from copy import copy
from fractions import Fraction
from itertools import combinations

import numpy as np


def _rref(rows, check):
    a = [[Fraction(v) for v in row] for row in rows]
    pivots, r = [], 0
    for c in range(len(a[0])):
        check()
        pivot = next((i for i in range(r, len(a)) if a[i][c]), None)
        if pivot is None:
            continue
        a[r], a[pivot] = a[pivot], a[r]
        divisor = a[r][c]
        a[r] = [v / divisor for v in a[r]]
        for i in range(len(a)):
            if i != r and a[i][c]:
                factor = a[i][c]
                a[i] = [x - factor * y for x, y in zip(a[i], a[r])]
        pivots.append(c)
        r += 1
        if r == len(a):
            break
    check()
    return a, pivots


class LineEvaluator:
    def __init__(self, ins, deadline=None):
        self.ins = ins
        self.deadline = deadline
        self.support_cache = {}
        self.line_cache = {}
        if ins.response != "mpc" or ins.M > 6:
            raise ValueError("Line evaluation requires common equations and M <= 6")
        if (
            not np.isfinite(ins.Q).all()
            or not np.array_equal(ins.Q, np.rint(ins.Q))
            or np.max(np.abs(ins.Q)) > 2**31
        ):
            raise ValueError("Q must contain integers")
        if not np.isfinite(ins.S).all() or not np.isin(ins.S, [0, 1]).all():
            raise ValueError("Use binary product features")
        offset = 0
        for size in ins.levels:
            if not np.all(ins.S[:, offset : offset + size].sum(axis=1) == 1):
                raise ValueError("Each product must select one level per attribute")
            offset += size
        if offset != ins.L or not np.isfinite(ins.R).all():
            raise ValueError("Invalid dimensions or nonfinite responses")
        self._check()
        original_q = ins.Q.astype(np.int64).tolist()
        row_ids = _rref(list(map(list, zip(*original_q))), self._check)[1]
        self.independent_row_indices = row_ids
        if len(row_ids) != ins.K:
            augmented = [
                [Fraction(v) for v in row] + [Fraction(float(ins.R[n, k])) for n in range(ins.N)]
                for k, row in enumerate(original_q)
            ]
            if any(p >= ins.L for p in _rref(augmented, self._check)[1]):
                raise ValueError("Equality responses are not exactly consistent")
            ins = copy(ins)
            ins.Q = ins.Q[row_ids].copy()
            ins.R = ins.R[:, row_ids].copy()
            self.ins = ins
        self.q = ins.Q.astype(np.int64).tolist()
        self.responses = [[Fraction(float(v)) for v in row] for row in ins.R]
        self._check()

    def _check(self):
        if self.deadline is not None and time.perf_counter() >= self.deadline:
            raise TimeoutError("independent original-system validation deadline")

    def support(self, ids):
        self._check()
        ids = tuple(sorted(ids))
        if ids in self.support_cache:
            return self.support_cache[ids]
        self._check()
        k, K, L = len(ids), self.ins.K, self.ins.L
        rows = [
            [self.q[t][l] for t in range(K)] + [-int(self.ins.S[j, l]) for j in ids] + [0]
            for l in range(L)
        ]
        rows.append([0] * K + [1] * k + [1])
        reduced, pivots = _rref(rows, self._check)
        self._check()
        columns = K + k
        if columns in pivots or len(pivots) != columns:
            result = None
        else:
            vals = [reduced[i][columns] for i in range(columns)]
            alpha = vals[K:]
            if not all(a > 0 for a in alpha):
                result = None
            else:
                beta = vals[:K]
                weights = alpha

                for l in range(L):
                    assert sum(
                        Fraction(int(self.ins.Q[t, l])) * beta[t] for t in range(K)
                    ) == sum(
                        Fraction(int(self.ins.S[j, l])) * weights[a] for a, j in enumerate(ids)
                    )
                assert sum(weights) == 1 and min(weights) > 0
                result = (beta, weights)
        self._check()
        self.support_cache[ids] = result
        return result

    def evaluate(self, selected):
        self._check()
        if any(
            not isinstance(v, (int, np.integer)) or isinstance(v, (bool, np.bool_))
            for v in selected
        ):
            raise ValueError("Product IDs must be integers")
        ids = tuple(sorted(map(int, selected)))
        if (
            len(ids) != self.ins.M
            or len(set(ids)) != len(ids)
            or min(ids) < 0
            or max(ids) >= self.ins.J
        ):
            raise ValueError("Select M distinct catalog products")
        if ids in self.line_cache:
            return self.line_cache[ids]
        self._check()
        values = [None] * self.ins.N
        witnesses = [None] * self.ins.N
        vertices = 0
        solutions = []
        for k in range(1, len(ids) + 1):
            for support in combinations(ids, k):
                item = self.support(support)
                if item is None:
                    continue
                beta, weights = item
                vertices += 1
                solutions.append(
                    {
                        "support": list(support),
                        "alpha": [str(a) for a in weights],
                        "beta": [str(b) for b in beta],
                    }
                )
                scores = [sum(r * b for r, b in zip(row, beta)) for row in self.responses]
                for n, value in enumerate(scores):
                    if values[n] is None or value > values[n]:
                        values[n] = value
                        witnesses[n] = vertices - 1
                self._check()
        purchases = [v is not None and v >= 0 for v in values]
        result = {
            "complete": True,
            "selected": list(ids),
            "customers_bought": sum(purchases),
            "objective": sum(purchases) / self.ins.N,
            "purchases": purchases,
            "worst_values_exact": [str(v) if v is not None else "-infinity" for v in values],
            "maximizers": witnesses,
            "solutions": solutions,
            "vertices": vertices,
            "evaluation": "exact_dual_vertices",
        }
        self._check()
        self.line_cache[ids] = result
        return result
