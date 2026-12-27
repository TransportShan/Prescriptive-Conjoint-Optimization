from __future__ import annotations

import hashlib
import json
import time

import numpy as np


def _check(deadline):
    if deadline is not None and time.perf_counter() >= deadline:
        raise TimeoutError("joint cut work deadline")


def _hash(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


class JointCuts:
    def __init__(self, ins, deadline=None, options=None):
        self.ins = ins
        self.deadline = deadline
        self.options = dict(
            max_witnesses_per_customer=3,
            max_rows=8,
            max_blocks=8,
            max_customers=3,
            max_transitions=150000,
            per_call_seconds=0.25,
            total_seconds=5.0,
            tolerance=1e-7,
        )
        if options:
            unknown = set(options) - set(self.options)
            if unknown:
                raise ValueError("Unknown joint options: " + str(sorted(unknown)))
            self.options.update(options)
        if not 1 <= ins.M <= ins.J:
            raise ValueError("Invalid original catalog/cardinality")
        if not 1 <= self.options["max_rows"] <= 12:
            raise ValueError("Explicit row cap must be <=12")
        for name in ("max_customers", "max_witnesses_per_customer", "max_blocks"):
            if type(self.options[name]) is not int or self.options[name] < 1:
                raise ValueError(name + " must be a positive integer")
        self.digest = ins.digest()
        self.registry = []
        self.by_customer = {n: [] for n in range(ins.N)}
        self._supports = []
        self._signatures = set()
        self._pattern_cache = {}
        self._oracle_cache = {}
        self._emitted = set()
        self.stats = dict(
            witnesses=0,
            duplicate_witnesses=0,
            witness_cap_skips=0,
            calls=0,
            blocks_considered=0,
            oracle_calls=0,
            oracle_cache_hits=0,
            completed_oracles=0,
            work_cap_skips=0,
            timed_out_oracles=0,
            transitions=0,
            states=0,
            cuts_found=0,
            unpriced_cuts=0,
            priced_cuts=0,
            separation_seconds=0.0,
            maximum_rows=0,
            maximum_customers=0,
            options=dict(self.options),
        )

    def add_witness(self, n, good, scenario):
        if isinstance(n, bool) or int(n) != n or not 0 <= int(n) < self.ins.N:
            raise ValueError("Invalid customer")
        n = int(n)
        values = list(good)
        if any(
            isinstance(j, (bool, np.bool_)) or int(j) != j or not 0 <= int(j) < self.ins.J
            for j in values
        ):
            raise ValueError("Use integer product IDs from the full catalog")
        support = tuple(sorted(set(map(int, values))))
        accepted = {
            "lowdim_interval",
            "exact_utility",
            "exact_lowdim_interval",
            "exact_original_utility",
        }
        if not isinstance(scenario, dict) or scenario.get("kind") not in accepted:
            raise ValueError("Specify an exact scenario or interval")
        if scenario.get("instance_sha256") != self.digest:
            raise ValueError("Witness belongs to another input instance")
        if scenario.get("full_catalog") is not True:
            raise ValueError("Compute the purchasing set over the full catalog")
        if scenario.get("customer", n) != n:
            raise ValueError("Witness customer mismatch")
        signature = (n, support)
        if signature in self._signatures:
            self.stats["duplicate_witnesses"] += 1
            return False
        if len(self.by_customer[n]) >= self.options["max_witnesses_per_customer"]:
            self.stats["witness_cap_skips"] += 1
            return False
        _check(self.deadline)
        idx = len(self.registry)
        record = dict(
            witness_id=idx,
            customer=n,
            good=list(support),
            scenario=dict(scenario),
            good_sha256=_hash(support),
            instance_sha256=self.digest,
        )
        record["witness_sha256"] = _hash(record)
        self.registry.append(record)
        self._supports.append(np.asarray(support, dtype=np.int32))
        self.by_customer[n].append(idx)
        self._signatures.add(signature)
        self.stats["witnesses"] += 1
        return True

    def _blocks(self, z, y, deadline=None):
        ranked = []
        selected_rows = {}
        for n, ids in self.by_customer.items():
            _check(deadline)
            if not ids or y[n] <= 1e-8:
                continue
            order = sorted(
                ids,
                key=lambda idx: (
                    float(z[self._supports[idx]].sum()),
                    len(self._supports[idx]),
                    idx,
                ),
            )
            selected_rows[n] = order
            ranked.append(
                (float(z[self._supports[order[0]]].sum()) - float(y[n]), -float(y[n]), n)
            )
        ranked.sort()
        customers = [t[2] for t in ranked]
        if len(customers) < 2:
            return []
        raw = [
            customers[:size]
            for size in range(2, self.options["max_customers"] + 1)
            if len(customers) >= size
        ]
        width = min(self.options["max_customers"], len(customers))

        offset = max(0, self.stats["calls"] - 1)
        for shift in range(min(len(customers), self.options["max_blocks"])):
            begin = (offset + shift) % len(customers)
            raw.append([customers[(begin + j) % len(customers)] for j in range(width)])
        blocks = []
        seen = set()
        for group in raw:
            _check(deadline)
            rowids = []

            for depth in range(self.options["max_witnesses_per_customer"]):
                for n in group:
                    if depth < len(selected_rows[n]) and len(rowids) < self.options["max_rows"]:
                        rowids.append(selected_rows[n][depth])
            key = tuple(sorted(rowids))
            if key not in seen:
                blocks.append(key)
                seen.add(key)
            if len(blocks) >= self.options["max_blocks"]:
                break
        return blocks

    def _patterns(self, rowids, deadline):
        if rowids in self._pattern_cache:
            return self._pattern_cache[rowids]
        _check(deadline)
        pattern = np.zeros(self.ins.J, dtype=np.uint16)
        requirements = {}
        for bit, idx in enumerate(rowids):
            _check(deadline)
            pattern[self._supports[idx]] |= 1 << bit
            n = self.registry[idx]["customer"]
            requirements[n] = requirements.get(n, 0) | (1 << bit)
        groups = {}
        for j, mask in enumerate(pattern):
            if j % 256 == 0:
                _check(deadline)
            groups.setdefault(int(mask), []).append(j)
        reward = [
            sum((mask & req) == req for req in requirements.values())
            for mask in range(1 << len(rowids))
        ]
        result = dict(pattern=pattern, groups=groups, requirements=requirements, reward=reward)
        if len(self._pattern_cache) >= 64:
            self._pattern_cache.pop(next(iter(self._pattern_cache)))
        self._pattern_cache[rowids] = result
        return result

    def _oracle(self, data, prices, deadline):
        prices = np.asarray(prices)
        if prices.shape != (self.ins.J,) or not np.isin(prices, [0, 1]).all():
            raise ValueError("Assign each product a price of zero or one")
        M = self.ins.M
        compressed = []
        for mask, ids in data["groups"].items():
            _check(deadline)

            zeros = sum(int(prices[j]) == 0 for j in ids)
            count = min(M, len(ids))
            compressed.extend((mask, 0) for _ in range(min(zeros, count)))
            compressed.extend((mask, 1) for _ in range(max(0, count - zeros)))

        layers = [{} for _ in range(M + 1)]
        layers[0][0] = 0
        transitions = 0
        try:
            for mask, price in compressed:
                _check(deadline)
                for count in range(M, 0, -1):
                    for state, cost in layers[count - 1].items():
                        transitions += 1
                        if transitions > self.options["max_transitions"]:
                            raise OverflowError("joint DP transition cap")
                        if transitions % 256 == 0:
                            _check(deadline)
                        target = state | mask
                        value = cost + price
                        old = layers[count].get(target)
                        if old is None or value < old:
                            layers[count][target] = value
            _check(deadline)
            if not layers[M]:
                raise AssertionError("Full-catalog compression lost every M-subset")
            psi = max(data["reward"][mask] - cost for mask, cost in layers[M].items())
            return int(psi), len(layers[M]), transitions
        finally:
            self.stats["transitions"] += transitions

    def _price_queries(self, data, z):
        pattern = data["pattern"]
        values = [np.zeros(self.ins.J, dtype=np.int8)]

        values.append((pattern != 0).astype(np.int8))
        row_count = max(1, self.stats["maximum_rows"])
        threshold = max(2, row_count // 2)
        pattern_pop = {mask: int(mask).bit_count() for mask in data["groups"]}
        values.append(
            np.asarray([pattern_pop[int(mask)] >= threshold for mask in pattern], dtype=np.int8)
        )

        values.append((z < 0.25).astype(np.int8))
        seen = set()
        result = []
        for p in values:
            key = p.tobytes()
            if key in seen:
                continue
            seen.add(key)

            if np.all(p == 1):
                continue
            result.append(p)
        return result

    def separate(self, zvals, yvals, deadline=None, max_cuts=20):
        start = time.perf_counter()
        z = np.asarray(zvals, dtype=float)
        y = np.asarray(yvals, dtype=float)
        if (
            z.shape != (self.ins.J,)
            or y.shape != (self.ins.N,)
            or not np.isfinite(z).all()
            or not np.isfinite(y).all()
        ):
            raise ValueError("Invalid master point")
        if max_cuts <= 0:
            return []
        remaining = self.options["total_seconds"] - self.stats["separation_seconds"]
        if remaining <= 0:
            return []
        limits = [start + self.options["per_call_seconds"], start + remaining]
        if deadline is not None:
            limits.append(deadline)
        if self.deadline is not None:
            limits.append(self.deadline)
        local = min(limits)
        self.stats["calls"] += 1
        rows = []
        try:
            for rowids in self._blocks(z, y, local):
                _check(local)
                self.stats["blocks_considered"] += 1
                self.stats["maximum_rows"] = max(self.stats["maximum_rows"], len(rowids))
                data = self._patterns(rowids, local)
                self.stats["maximum_customers"] = max(
                    self.stats["maximum_customers"], len(data["requirements"])
                )
                lhs = float(sum(y[n] for n in data["requirements"]))
                for prices in self._price_queries(data, z):
                    _check(local)
                    key = (rowids, prices.tobytes())
                    self.stats["oracle_calls"] += 1
                    if key in self._oracle_cache:
                        psi, states = self._oracle_cache[key]
                        self.stats["oracle_cache_hits"] += 1
                    else:
                        try:
                            psi, states, _ = self._oracle(data, prices, local)
                        except OverflowError:
                            self.stats["work_cap_skips"] += 1
                            continue
                        self.stats["completed_oracles"] += 1
                        self.stats["states"] += states
                        if len(self._oracle_cache) >= 256:
                            self._oracle_cache.pop(next(iter(self._oracle_cache)))
                        self._oracle_cache[key] = (psi, states)
                    violation = lhs - float(prices @ z) - psi
                    if violation <= self.options["tolerance"]:
                        continue
                    product_coeff = {int(j): -int(prices[j]) for j in np.flatnonzero(prices)}
                    signature = (
                        tuple(sorted(data["requirements"])),
                        tuple(product_coeff.items()),
                        psi,
                    )
                    if signature in self._emitted:
                        continue
                    priced = bool(product_coeff)
                    cut = dict(
                        kind="joint_priced_block" if priced else "joint_capacity_block",
                        y={int(n): 1 for n in data["requirements"]},
                        z=product_coeff,
                        rhs=int(psi),
                        violation=float(violation),
                        witness_ids=list(rowids),
                        witness_sha256=[self.registry[idx]["witness_sha256"] for idx in rowids],
                        instance_sha256=self.digest,
                        dp_complete=True,
                        dp_states=int(states),
                        witness_rows=len(rowids),
                        customer_count=len(data["requirements"]),
                        fixed_cardinality=int(self.ins.M),
                        coefficient_arithmetic="integer",
                        _dedup_signature=signature,
                    )
                    rows.append(cut)
        except TimeoutError:
            self.stats["timed_out_oracles"] += 1
        finally:
            self.stats["separation_seconds"] += time.perf_counter() - start
        rows.sort(key=lambda row: -row["violation"])
        rows = rows[:max_cuts]
        for row in rows:
            self._emitted.add(row.pop("_dedup_signature"))
            self.stats["cuts_found"] += 1
            self.stats["priced_cuts" if row["z"] else "unpriced_cuts"] += 1
        return rows
