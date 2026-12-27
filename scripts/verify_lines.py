import csv
import json
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, product
from math import lcm
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"
if not __debug__:
    raise RuntimeError("Run Python with assertions enabled.")


def row_reduce(rows, ncols):
    a = [list(map(F, r)) for r in rows if any(r)]
    piv = []
    for col in range(ncols):
        i = len(piv)
        j = next((j for j in range(i, len(a)) if a[j][col]), None)
        if j is None:
            continue
        a[i], a[j] = a[j], a[i]
        c = a[i][col]
        a[i] = [v / c for v in a[i]]
        for k in range(len(a)):
            if k != i and a[k][col]:
                r = a[k][col]
                a[k] = [v - r * w for v, w in zip(a[k], a[i])]
        piv.append(col)
        if len(piv) == ncols:
            break
    return a, piv


def expand(a):
    den = lcm(*(v.denominator for v in a))
    return den, [int(v * den) for v in a]


def build():
    obj = json.loads((DATA / "panels.json").read_bytes())
    q = obj["Q"]
    L = len(q)
    assert L == sum(obj["levels"]) == 31
    aug = [list(v) + [int(k == i) for i in range(L)] for k, v in enumerate(zip(*q))]
    a, pivs = row_reduce(aug, L)
    assert len(pivs) == L
    inv = [r[L:] for r in a]
    den, flat = expand([v for row in inv for v in row])
    inv = np.array(flat, dtype=object).reshape(L, L)
    assert (np.asarray(q, dtype=object).T @ inv == den * np.eye(L, dtype=int)).all()
    start = [0, 5, 13, 22]
    B = [
        tuple(sum(inv[:, j + s] for j, s in zip(line, start)))
        for line in product(*(range(k) for k in obj["levels"]))
    ]
    R = [[expand(list(map(F, row))) for row in panel] for panel in obj["R"]]

    @lru_cache(None)
    def cert(k, ids):
        d = len(ids)
        cols = [B[j] for j in ids]

        nullcols = [v[k:] for v in cols]
        if d > 1 and any(not any(v) for v in nullcols):
            return None
        a, piv = row_reduce(zip(*nullcols), d)
        if len(piv) != d - 1:
            return None
        free = next(i for i in range(d) if i not in piv)
        alpha = [F(1)] * d
        for i, j in enumerate(piv):
            alpha[j] = -a[i][free]
        if min(alpha) <= 0:
            return None
        _, alpha = expand(alpha)
        beta = [sum(v * w for v, w in zip(row, alpha)) for row in zip(*cols)]
        assert not any(beta[k:])
        return alpha, beta[:k]

    @lru_cache(None)
    def signs(t, k, ids):
        out = [False] * 50
        for size in range(1, min(len(ids), 32 - k) + 1):
            for subset in combinations(ids, size):
                z = cert(k, subset)
                if z is None:
                    continue
                alpha, beta = z
                coeff = [(i, b) for i, b in enumerate(beta) if b]
                for idx, (_, v) in enumerate(R[t][:50]):
                    if not out[idx] and sum(v[i] * b for i, b in coeff) >= 0:
                        out[idx] = True
                if all(out):
                    return tuple(out)
        return tuple(out)

    with (DATA / "results.csv").open(encoding="utf-8", newline="") as f:
        results = list(csv.DictReader(f))
    assert len(results) == 8640
    checks = {}
    for rec in results:
        n, m, t, k = (int(rec[c]) for c in ("N", "M", "T", "K"))
        ids = tuple(int(rec["product_" + str(i)]) for i in range(1, m + 1))
        assert len(set(ids)) == m and 0 <= min(ids) and max(ids) < len(B)
        count = sum(signs(t, k, ids)[:n])
        assert count == int(rec["buyers"]), (rec["method"], rec["case_id"], ids, count)
        assert abs(count / n - float(rec["lower_bound"])) <= 2e-7
        checks[rec["method"]] = checks.get(rec["method"], 0) + n
    assert len(checks) == 4 and set(checks.values()) == {86400}
    print("Verified 8640 product lines and", sum(checks.values()), "customer decisions.")

    five = (1, 9, 117, 405, 1785)
    for m, target in ((2, 0), (3, 20), (4, 25), (5, 30)):
        counts = sorted(sum(signs(8, 29, x)[:30]) for x in combinations(five, m))
        assert counts[-1] == target, (m, counts)
        if m == 4:
            assert counts == [19, 21, 22, 25, 25]
    other = (0, 58, 415, 1218)
    assert [i + 1 for i, yes in enumerate(signs(8, 29, other)[:30]) if not yes] == [16]
    assert [c for c in combinations(five, 3) if signs(8, 29, c)[15]] == [(9, 117, 405)]
    projections = [[F(int(x), den) for x in B[j][29:]] for j in five]
    assert projections == [
        [F(a, 24), F(b, 24)] for a, b in [(-3, -7), (-6, 18), (-33, -21), (9, -11), (42, 34)]
    ]
    for sub, w in [((9, 117, 405), [23, 4, 30]), ((1, 9, 405), [1, 1, 1])]:
        alpha, beta = cert(29, sub)
        assert alpha == w
        scale, values = R[8][15]
        score = F(sum(int(z) * v for z, v in zip(beta, values)), int(den) * scale * sum(alpha))
        print(
            "Figure 2",
            sub,
            "weights",
            alpha,
            "divided by",
            sum(alpha),
            "weighted utility",
            float(score),
        )


if __name__ == "__main__":
    build()
