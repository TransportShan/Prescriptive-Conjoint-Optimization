from __future__ import annotations

import hashlib
import heapq
import json
import time
from fractions import Fraction
from pathlib import Path

import numpy as np


def _check(deadline):
    if deadline is not None and time.perf_counter() >= deadline:
        raise TimeoutError("capacity-cut budget exhausted")


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


class CapacityCuts:
    def __init__(self, ins, lowdata, deadline=None):
        started = time.perf_counter()
        self.N, self.J, self.M = ins.N, ins.J, ins.M
        self.rows = []
        self.stats = dict(
            preprocessing_seconds=0.0,
            eligible_customers=0,
            impossible_customers=0,
            singleton_skipped_customers=0,
            nonempty_unusable_customers=0,
            unusable_counts={},
            separation_calls=0,
            separation_seconds=0.0,
            rows_returned=0,
            applicability="not_prepared",
        )
        self.support_registry = dict(
            kind="exact_lowdim_complete_pair_classification",
            instance_sha256=ins.digest(),
            adapter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            full_catalog=True,
            ties_buy=True,
            distinct_products=ins.M,
            customers={},
        )
        if lowdata is None or getattr(lowdata, "d", None) not in (0, 1):
            self.stats["applicability"] = "no_exact_dimension_zero_or_one_data"
            self.stats["preprocessing_seconds"] = time.perf_counter() - started
            return
        if ins.response != "mpc" or not isinstance(ins.M, int) or ins.M < 2 or ins.M > ins.J:
            raise ValueError("Capacity cuts require affine MPC and 2 <= M <= J")
        if not np.array_equal(ins.Q, np.rint(ins.Q)):
            raise ValueError("Capacity cuts require integer Q")
        _check(deadline)
        signs = np.asarray(lowdata.signs)
        if signs.shape != (ins.J,) or not np.isin(signs, [-1, 0, 1]).all():
            raise ValueError("Malformed lowdim signs")
        if len(lowdata.customers) != ins.N:
            raise ValueError("Lowdim customer dimension mismatch")
        if lowdata.metadata.get("exact_nullity") != lowdata.d:
            raise ValueError("Missing exact nullity metadata")
        if lowdata.metadata.get("exact_Q_rank") != ins.L - lowdata.d:
            raise ValueError("Rank metadata inconsistent with instance")
        if lowdata.d:
            basis = tuple(lowdata.basis)
            if (
                len(basis) != ins.L
                or not all(isinstance(v, Fraction) for v in basis)
                or not any(basis)
            ):
                raise ValueError("Malformed exact null vector")
            for row in ins.Q:
                _check(deadline)
                if sum((int(a) * b for a, b in zip(row, basis)), Fraction(0)):
                    raise ValueError("Basis is not in the original nullspace")
            actual = []
            for j, picks in enumerate(ins.picks):
                if j % 128 == 0:
                    _check(deadline)
                b = sum((basis[l] for l in picks), Fraction(0))
                actual.append((b > 0) - (b < 0))
            if not np.array_equal(signs, actual):
                raise ValueError("Inconsistent slope signs")
            self.support_registry["null_vector"] = list(map(str, basis))
        elif np.any(signs):
            raise ValueError("Expected zero slopes in dimension zero")
        positive, negative = np.flatnonzero(signs > 0), np.flatnonzero(signs < 0)
        active = signs != 0
        self.support_registry["exact_nullity"] = int(lowdata.d)
        self.support_registry["structural_arithmetic"] = lowdata.metadata.get(
            "structural_arithmetic"
        )
        for n, c in enumerate(lowdata.customers):
            _check(deadline)
            always = np.asarray(c.always, dtype=bool)
            index = np.asarray(c.group_index)
            if always.shape != (ins.J,) or index.shape != (ins.J,):
                raise ValueError("Malformed customer root classification")
            if np.any(always & active) or np.any(index[~active] != -1):
                raise ValueError("Zero-slope/root classification mismatch")
            if np.any(always):
                self.stats["singleton_skipped_customers"] += 1
                self.support_registry["customers"][str(n)] = dict(
                    skipped="successful_singleton", singleton_ids=np.flatnonzero(always).tolist()
                )
                continue
            if not all(isinstance(r, Fraction) for r in c.roots):
                raise ValueError("Capacity classification requires exact rational roots")
            if any(a >= b for a, b in zip(c.roots, c.roots[1:])) or len(c.groups) != len(c.roots):
                raise ValueError("Root groups must be strictly ordered")
            seen = np.zeros(ins.J, dtype=bool)
            for k, group in enumerate(c.groups):
                if k % 128 == 0:
                    _check(deadline)
                ids = np.asarray(group)
                if ids.ndim != 1 or ids.dtype.kind not in "iu" or not len(ids):
                    raise ValueError("Malformed root group")
                if np.any(ids < 0) or np.any(ids >= ins.J):
                    raise ValueError("Invalid root group product IDs")
                for j in ids:
                    if seen[j] or index[j] != k:
                        raise ValueError("Overlapping/inconsistent root groups")
                    seen[j] = True
            if not np.array_equal(seen, active):
                raise ValueError("Missing nonzero product in the root groups")
            ordered_digest = _digest(
                dict(
                    roots=list(map(str, c.roots)),
                    group_index=index.tolist(),
                    always=np.flatnonzero(always).tolist(),
                    signs=signs.tolist(),
                )
            )

            useful = np.zeros(ins.J, dtype=bool)
            first_positive = int(index[positive].min()) if len(positive) else None
            last_negative = int(index[negative].max()) if len(negative) else None
            if first_positive is not None and last_negative is not None:
                useful[positive] = index[positive] <= last_negative
                useful[negative] = index[negative] >= first_positive
            unusable = np.flatnonzero(~useful).astype(int)
            impossible = not bool(np.any(useful))
            self.rows.append((n, unusable, impossible))
            self.stats["eligible_customers"] += 1
            self.stats["impossible_customers"] += int(impossible)
            self.stats["nonempty_unusable_customers"] += int(bool(len(unusable)))
            self.stats["unusable_counts"][str(n)] = int(len(unusable))
            self.support_registry["customers"][str(n)] = dict(
                root_order_sha256=ordered_digest,
                first_positive_root_index=first_positive,
                last_negative_root_index=last_negative,
                unusable_product_ids=unusable.tolist(),
                impossible=impossible,
                complete_pair_characterization=True,
            )
        _check(deadline)
        self.stats["applicability"] = "exact_complete_lowdim_pair_classification"
        self.stats["preprocessing_seconds"] = time.perf_counter() - started
        self.support_registry["registry_sha256"] = _digest(self.support_registry)

    def _row(self, n, cy, products, rhs, kind, amount=None):
        row = dict(
            y={int(n): int(cy)},
            z={int(j): 1 for j in products},
            rhs=int(rhs),
            kind=kind,
            support_id=str(n),
            support_registry_sha256=self.support_registry.get("registry_sha256"),
        )
        if amount is not None:
            row["violation"] = float(amount)
        return row

    def static_rows(self):
        return [
            self._row(n, 1, (), 0, "capacity_impossible_customer")
            for n, unused, impossible in self.rows
            if impossible
        ]

    def separate(self, zvals, yvals, max_cuts=20, deadline=None):
        started = time.perf_counter()
        self.stats["separation_calls"] += 1
        try:
            if isinstance(max_cuts, bool) or not isinstance(max_cuts, int) or max_cuts < 0:
                raise ValueError("max_cuts must be a nonnegative integer")
            z = np.asarray(zvals, dtype=float)
            y = np.asarray(yvals, dtype=float)
            if (
                z.shape != (self.J,)
                or y.shape != (self.N,)
                or not np.isfinite(z).all()
                or not np.isfinite(y).all()
            ):
                raise ValueError("Invalid fractional point dimensions or values")
            candidates = []
            for n, unused, impossible in self.rows:
                _check(deadline)
                if impossible:
                    if y[n] > 1e-7:
                        candidates.append(
                            self._row(n, 1, (), 0, "capacity_impossible_customer", y[n])
                        )
                    continue
                amount = 2 * y[n] + float(np.sum(z[unused])) - self.M
                if amount > 1e-7:
                    candidates.append(
                        self._row(n, 2, unused, self.M, "capacity_minimum_two_useful", amount)
                    )
                if len(unused) >= self.M - 1:
                    chosen = heapq.nlargest(self.M - 1, unused, key=lambda j: (z[j], -int(j)))
                    amount = y[n] + sum(z[j] for j in chosen) - (self.M - 1)
                    if amount > 1e-7:
                        candidates.append(
                            self._row(
                                n,
                                1,
                                chosen,
                                self.M - 1,
                                "capacity_unusable_completion_conflict",
                                amount,
                            )
                        )
            _check(deadline)
            candidates.sort(key=lambda row: row["violation"], reverse=True)
            returned = candidates[:max_cuts]
            self.stats["rows_returned"] += len(returned)
            return returned
        finally:
            self.stats["separation_seconds"] += time.perf_counter() - started
