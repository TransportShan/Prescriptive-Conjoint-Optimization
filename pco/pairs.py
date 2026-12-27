from __future__ import annotations

import time
from dataclasses import dataclass
from fractions import Fraction
from math import gcd, isfinite, lcm

import numpy as np


def _budget(deadline):
    if deadline is not None and time.perf_counter() >= deadline:
        raise TimeoutError("geometric pair preprocessing/search budget exhausted")


@dataclass
class PairGeometry:
    zero_ids: list[int]
    rays: dict
    signed_scales: list[Fraction]
    keys: list[tuple | None]
    intercepts: list[list[Fraction]]
    scaled_intercepts: list[list[Fraction | None]]
    lower: np.ndarray
    upper: np.ndarray
    zero_masks: dict[int, int]
    metadata: dict


def _enclosing_float(q):
    try:
        value = float(q)
    except OverflowError:
        return -np.inf, np.inf
    if not isfinite(value):
        return -np.inf, np.inf
    represented = Fraction(value)
    lower = float(np.nextafter(value, -np.inf)) if represented > q else value
    upper = float(np.nextafter(value, np.inf)) if represented < q else value
    return lower, upper


def prepare_pair_geometry(ins, deadline=None):
    start = time.perf_counter()
    if ins.response != "mpc" or ins.M != 2:
        raise ValueError("Pair search requires common equations and M = 2")
    if not np.array_equal(ins.Q, np.rint(ins.Q)):
        raise ValueError("Use integer entries in Q")
    _budget(deadline)
    K, L, N = ins.K, ins.L, ins.N
    mat = [
        [Fraction(int(ins.Q[k, l])) for l in range(L)]
        + [Fraction(float(ins.R[n, k])) for n in range(N)]
        for k in range(K)
    ]
    r, pivots = 0, []
    for c in range(L):
        _budget(deadline)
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
    if any(any(row[L:]) for row in mat[r:]):
        raise ValueError("Inconsistent responses in dependent rows of Q")
    free = [l for l in range(L) if l not in pivots]
    H = []
    for f in free:
        h = [Fraction(0) for _ in range(L)]
        h[f] = Fraction(1)
        for i, c in enumerate(pivots):
            h[c] = -mat[i][f]
        H.append(h)
    zero_ids, rays, scales, keys = [], {}, [], []
    for j, picks in enumerate(ins.picks):
        if j % 128 == 0:
            _budget(deadline)
        b = [sum((h[l] for l in picks), Fraction(0)) for h in H]
        if not any(b):
            zero_ids.append(j)
            scales.append(Fraction(0))
            keys.append(None)
            continue
        den = lcm(*(v.denominator for v in b))
        vec = [v.numerator * (den // v.denominator) for v in b]
        g = gcd(*vec)
        primitive = [v // g for v in vec]
        orientation = 1 if next(v for v in primitive if v) > 0 else -1
        key = tuple(orientation * v for v in primitive)
        scale = orientation * Fraction(g, den)
        keys.append(key)
        scales.append(scale)
        rays.setdefault(key, {"positive": [], "negative": []})[
            "positive" if scale > 0 else "negative"
        ].append(j)
    intercepts, scaled_intercepts = [], []
    particular_utilities = []
    lower, upper = np.full((N, ins.J), np.nan), np.full((N, ins.J), np.nan)
    zero_masks = {j: 0 for j in zero_ids}
    for n in range(N):
        _budget(deadline)
        u0 = [Fraction(0) for _ in range(L)]
        for i, c in enumerate(pivots):
            u0[c] = mat[i][L + n]
        particular_utilities.append(u0)
        row = [sum((u0[l] for l in picks), Fraction(0)) for picks in ins.picks]
        intercepts.append(row)
        scaled_row = []
        for j, a in enumerate(row):
            if j % 256 == 0:
                _budget(deadline)
            if scales[j]:
                value = a / abs(scales[j])
                scaled_row.append(value)
                lower[n, j], upper[n, j] = _enclosing_float(value)
            else:
                scaled_row.append(None)
                if a >= 0:
                    zero_masks[j] |= 1 << n
        scaled_intercepts.append(scaled_row)
    z = len(zero_ids)
    opposite = sum(len(v["positive"]) * len(v["negative"]) for v in rays.values())
    zz, zn = z * (z - 1) // 2, z * (ins.J - z)
    result = PairGeometry(
        zero_ids,
        rays,
        scales,
        keys,
        intercepts,
        scaled_intercepts,
        lower,
        upper,
        zero_masks,
        {
            "exact_Q_rank": len(pivots),
            "exact_nullity": len(free),
            "zero_projection_products": z,
            "undirected_ray_groups": len(rays),
            "opposite_ray_pairs": opposite,
            "zero_zero_pairs": zz,
            "zero_nonzero_pairs": zn,
            "nonopposite_nonzero_pairs_proven_zero": ins.J * (ins.J - 1) // 2
            - zz
            - zn
            - opposite,
            "preprocessing_seconds": time.perf_counter() - start,
            "structural_arithmetic": "exact rational",
            "sign_evaluation": "binary64 intervals and exact rational signs",
            "cross_method_preprocessing_cache": False,
        },
    )
    result.particular_utilities = particular_utilities
    result.utility_basis = H
    result.free_columns = free
    return result


def pair_customer_mask(data, j, k):
    if j == k:
        raise ValueError("two distinct products required")
    sj, sk = data.signed_scales[j], data.signed_scales[k]
    if not sj and not sk:
        return data.zero_masks[j] | data.zero_masks[k]
    if not sj:
        return data.zero_masks[j]
    if not sk:
        return data.zero_masks[k]
    if data.keys[j] != data.keys[k] or sj * sk > 0:
        return 0
    result = 0
    for n, row in enumerate(data.scaled_intercepts):
        if row[j] + row[k] >= 0:
            result |= 1 << n
    return result


def _opposite_scores(data, positive, negative, N, deadline):
    scores = np.zeros((len(positive), len(negative)), dtype=np.int32)
    fallbacks = 0
    for n in range(N):
        _budget(deadline)

        lo = np.nextafter(
            data.lower[n, positive][:, None] + data.lower[n, negative][None, :], -np.inf
        )
        hi = np.nextafter(
            data.upper[n, positive][:, None] + data.upper[n, negative][None, :], np.inf
        )
        good = lo >= 0
        uncertain = ~(good | (hi < 0))
        for count, (ii, jj) in enumerate(zip(*np.nonzero(uncertain))):
            if count % 256 == 0:
                _budget(deadline)
            j, k = int(positive[ii]), int(negative[jj])
            good[ii, jj] = data.scaled_intercepts[n][j] + data.scaled_intercepts[n][k] >= 0
            fallbacks += 1
        scores += good
    return scores, fallbacks


def solve_pair_geometry(ins, time_limit=15.0, config=None):
    start = time.perf_counter()
    deadline = start + max(0.0, time_limit)
    options = {"block_size": 64, **(config or {})}
    result = {
        "method": "pairs",
        "certified_optimal": False,
        "incumbent": None,
        "selected": None,
        "upper_bound": 1.0,
        "upper_bound_source": "SOC_domain",
        "events": [],
    }
    try:
        data = prepare_pair_geometry(ins, deadline)
    except (ValueError, TimeoutError) as exc:
        result.update(
            status="unsupported" if isinstance(exc, ValueError) else "preprocess_time_limit",
            reason=str(exc),
            build_seconds=time.perf_counter() - start,
            solve_wall_seconds=time.perf_counter() - start,
            elapsed_seconds=time.perf_counter() - start,
        )
        return result
    result["preprocessing"] = data.metadata
    result["build_seconds"] = time.perf_counter() - start
    block_size = int(options["block_size"])
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    best, selected, scored, fallbacks = -1, None, 0, 0
    complete = False

    def incumbent(j, k, count):
        nonlocal best, selected
        if count > best:
            best, selected = int(count), [int(j), int(k)]
            result["events"].append(
                {
                    "time_seconds": time.perf_counter() - start,
                    "objective": best / ins.N,
                    "selected": selected,
                    "upper_bound": 1.0,
                    "objective_source": "exact projected-pair geometry",
                }
            )

    try:
        _budget(deadline)
        incumbent(0, 1, pair_customer_mask(data, 0, 1).bit_count())
        nonzero = next((j for j, s in enumerate(data.signed_scales) if s), None)

        if nonzero is not None:
            for j in data.zero_ids:
                _budget(deadline)
                incumbent(j, nonzero, data.zero_masks[j].bit_count())
        for ii, j in enumerate(data.zero_ids[:-1]):
            _budget(deadline)
            mj = data.zero_masks[j]
            for k in data.zero_ids[ii + 1 :]:
                if scored % 256 == 0:
                    _budget(deadline)
                incumbent(j, k, (mj | data.zero_masks[k]).bit_count())
                scored += 1
            if best == ins.N:
                break
        if best != ins.N:
            for group in data.rays.values():
                _budget(deadline)
                positive = np.asarray(group["positive"], dtype=np.int32)
                negative = np.asarray(group["negative"], dtype=np.int32)
                if not len(positive) or not len(negative):
                    continue
                for first in range(0, len(positive), block_size):
                    _budget(deadline)
                    pp = positive[first : first + block_size]
                    scores, exact = _opposite_scores(data, pp, negative, ins.N, deadline)
                    fallbacks += exact
                    scored += scores.size
                    at = np.unravel_index(int(np.argmax(scores)), scores.shape)
                    incumbent(pp[at[0]], negative[at[1]], scores[at])
                    if best == ins.N:
                        break
                if best == ins.N:
                    break
        complete = True
    except TimeoutError:
        pass
    result.update(
        status="optimal" if complete else "time_limit",
        geometric_search_completed=complete,
        pairs_scored=scored,
        exact_sign_fallbacks=fallbacks,
        total_pairs=ins.J * (ins.J - 1) // 2,
        solve_wall_seconds=time.perf_counter() - start,
    )
    if selected is not None:
        certified = complete or best == ins.N
        result.update(
            incumbent=best / ins.N,
            selected=selected,
            products=ins.S[selected].astype(int).tolist(),
            certified_optimal=certified,
            upper_bound=best / ins.N if certified else 1.0,
            upper_bound_source="complete_projected_pair_classification_or_SOC_one"
            if certified
            else "SOC_domain",
        )
    result["elapsed_seconds"] = time.perf_counter() - start
    return result
