from __future__ import annotations

import time
from dataclasses import dataclass
from fractions import Fraction

import numpy as np


class PreparationRefused(ValueError):
    pass


def _check_deadline(deadline):
    if deadline is not None and time.perf_counter() >= deadline:
        raise TimeoutError("lowdim preprocessing/build budget exhausted")


@dataclass
class CustomerIntervals:
    always: np.ndarray
    base: np.ndarray
    group_index: np.ndarray
    groups: list[np.ndarray]
    roots: list[Fraction]


@dataclass
class LowDimData:
    d: int
    signs: np.ndarray
    customers: list[CustomerIntervals]
    basis: list[Fraction] | None
    metadata: dict


def prepare_lowdim(ins, deadline=None):
    start = time.perf_counter()
    if ins.response != "mpc":
        raise PreparationRefused("Thresholds require common survey equations")
    if not np.array_equal(ins.Q, np.rint(ins.Q)):
        raise PreparationRefused("Use integer entries in Q")
    _check_deadline(deadline)
    K, L, N = ins.K, ins.L, ins.N

    mat = [
        [Fraction(int(ins.Q[k, l])) for l in range(L)]
        + [Fraction(float(ins.R[n, k])) for n in range(N)]
        for k in range(K)
    ]
    pivots = []
    r = 0
    for c in range(L):
        _check_deadline(deadline)
        p = next((i for i in range(r, K) if mat[i][c]), None)
        if p is None:
            continue
        mat[r], mat[p] = mat[p], mat[r]
        v = mat[r][c]
        mat[r][c:] = [x / v for x in mat[r][c:]]
        for i in range(K):
            if i != r and mat[i][c]:
                v = mat[i][c]
                mat[i][c:] = [x - v * y for x, y in zip(mat[i][c:], mat[r][c:])]
        pivots.append(c)
        r += 1
        if r == K:
            break
    for row in mat[r:]:
        if any(row[L:]):
            raise PreparationRefused("Inconsistent responses in dependent rows of Q")
    d = L - len(pivots)
    if d not in (0, 1):
        raise PreparationRefused(f"Expected nullity zero or one, got {d}")
    free = [l for l in range(L) if l not in pivots]
    h = None
    if d:
        h = [Fraction(0) for _ in range(L)]
        h[free[0]] = Fraction(1)
        for i, c in enumerate(pivots):
            h[c] = -mat[i][free[0]]
    slopes = [sum((h[l] for l in p), Fraction(0)) if d else Fraction(0) for p in ins.picks]
    signs = np.asarray([(b > 0) - (b < 0) for b in slopes], dtype=np.int8)
    customers = []
    near_zero_constants = 0
    root_counts = []
    for n in range(N):
        _check_deadline(deadline)
        u0 = [Fraction(0) for _ in range(L)]
        for i, c in enumerate(pivots):
            u0[c] = mat[i][L + n]
        aa = [sum((u0[l] for l in p), Fraction(0)) for p in ins.picks]
        always = np.asarray([not slopes[j] and aa[j] >= 0 for j in range(ins.J)], dtype=bool)
        near_zero_constants += sum(
            0 < abs(float(aa[j])) <= 1e-7 for j in range(ins.J) if not slopes[j]
        )
        records = [(-aa[j] / slopes[j], j) for j in range(ins.J) if slopes[j]]
        records.sort(key=lambda q: q[0])
        _check_deadline(deadline)
        roots, groups_list = [], []
        for root, j in records:
            if not roots or root != roots[-1]:
                roots.append(root)
                groups_list.append([])
            groups_list[-1].append(j)
        group_index = np.full(ins.J, -1, dtype=np.int32)
        groups = []
        for k, ids in enumerate(groups_list):
            arr = np.asarray(ids, dtype=np.int32)
            groups.append(arr)
            group_index[arr] = k
        base = always | (signs < 0)
        customers.append(CustomerIntervals(always, base, group_index, groups, roots))
        root_counts.append(len(roots))
    return LowDimData(
        d,
        signs,
        customers,
        h,
        {
            "structural_arithmetic": "exact rational",
            "rational_preprocessing_seconds": time.perf_counter() - start,
            "exact_Q_rank": len(pivots),
            "exact_nullity": d,
            "zero_slope_products": int(np.sum(signs == 0)),
            "near_zero_nonzero_constant_utilities": int(near_zero_constants),
            "root_groups_per_customer": root_counts,
            "intervals_per_customer": [k + 1 for k in root_counts],
            "endpoint_cuts": "redundant",
            "cross_method_preprocessing_cache": False,
        },
    )


def interval_support(data, n, interval):
    c = data.customers[n]
    return np.flatnonzero(
        c.always
        | ((data.signs > 0) & (c.group_index < interval))
        | ((data.signs < 0) & (c.group_index >= interval))
    )


def scan_fractional(data, z, n):
    z = np.asarray(z, dtype=float)
    c = data.customers[n]
    base = float(np.sum(z[c.base]))
    if not c.groups:
        return base, 0
    ids = np.flatnonzero(data.signs)
    change = np.bincount(
        c.group_index[ids], weights=z[ids] * data.signs[ids], minlength=len(c.groups)
    )
    values = np.r_[base, base + np.cumsum(change)]
    k = int(np.argmin(values))
    return float(values[k]), k
