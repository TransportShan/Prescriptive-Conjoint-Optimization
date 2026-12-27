from __future__ import annotations

import hashlib
import math
import time
import traceback
from copy import copy
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np

from . import model as core
from . import pairs as pg
from . import thresholds as ld

DEFAULT = dict(
    OutputFlag=0,
    Threads=1,
    Seed=0,
    MIPGap=0.0,
    MIPGapAbs=0.0,
    FeasibilityTol=1e-8,
    IntFeasTol=1e-8,
    Presolve=2,
    MIPFocus=1,
    Cuts=2,
)


def _check(deadline):
    if time.perf_counter() >= deadline:
        raise TimeoutError("operator wall budget")


def _extra_cut_options(supplied):
    defaults = dict(
        extra_cut_seconds=5.0,
        extra_cut_preprocessing_seconds=2.0,
        extra_cut_repair_seconds=2.0,
        extra_cut_max_total=100,
        extra_cut_max_per_round=20,
        extra_cut_max_root_rounds=10,
        joint_cut_root_only=True,
        joint_cut_max_empty_rounds=3,
        joint_cut_max_customers=3,
        joint_cut_max_witnesses_per_customer=3,
        joint_cut_max_witnesses_per_block=8,
        joint_cut_max_blocks=8,
    )
    result = {key: supplied.pop(key, default) for key, default in defaults.items()}
    for key, default in defaults.items():
        value = result[key]
        if isinstance(default, bool):
            if type(value) is not bool:
                raise ValueError(key + " must be boolean")
        elif isinstance(default, int):
            minimum = 2 if key == "joint_cut_max_customers" else 1
            if key.startswith("extra_cut_"):
                minimum = 0
            if type(value) is not int or not minimum <= value <= default:
                raise ValueError(f"{key} must be an integer in [{minimum},{default}]")
        elif (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0 <= value <= default
        ):
            raise ValueError(f"{key} must be finite in [0,{default}]")
    return result


def _capacity_applicability(ins, lowdata):
    if ins.response != "mpc":
        return "unsupported_response_requires_equality_mpc"
    if not 2 <= ins.M <= ins.J:
        return "unsupported_cardinality_requires_2_to_J"
    if not np.array_equal(ins.Q, np.rint(ins.Q)):
        return "nonintegral_Q"
    if lowdata is None:
        return "exact_lowdim_data_unavailable"
    if getattr(lowdata, "d", None) not in (0, 1):
        return "exact_dimension_not_zero_or_one"
    if lowdata.metadata.get("exact_nullity") != lowdata.d:
        return "exact_nullity_metadata_mismatch"
    if lowdata.metadata.get("exact_Q_rank") != ins.L - lowdata.d:
        return "exact_rank_metadata_mismatch"
    return "exact_dimension_zero_or_one"


class _ExtraCutGate:
    def __init__(self, options, stats):
        self.options, self.stats = options, stats
        self.active = dict(capacity=False, joint=False)
        self.stats.update(
            policy=dict(options),
            extra_cuts_added=0,
            joint_empty_rounds=0,
            joint_empty_rounds_total=0,
            stop_reason=None,
            capacity_stop_reason=None,
            joint_stop_reason=None,
        )

    def eligible(self, root):
        s, p = self.stats, self.options
        reason = None
        if s["extra_cuts_added"] >= p["extra_cut_max_total"]:
            reason = "total_extra_cut_cap"
        elif s["separation_seconds"] >= p["extra_cut_seconds"]:
            reason = "extra_separation_budget"
        elif p["extra_cut_max_per_round"] == 0:
            reason = "per_round_cut_cap_zero"
        if reason:
            s["stop_reason"] = reason
            self.active = dict(capacity=False, joint=False)
            return []
        rounds = s["root_extra_passes" if root else "nonroot_extra_passes"]
        if rounds >= p["extra_cut_max_root_rounds"]:
            s["stop_reason"] = "root_round_cap" if root else "nonroot_round_cap"
            if root and p["joint_cut_root_only"]:
                self.active = dict(capacity=False, joint=False)
            return []
        return [
            label
            for label, active in self.active.items()
            if active and (root or (label == "joint" and not p["joint_cut_root_only"]))
        ]

    def room(self, added_this_round=0):
        return max(
            0,
            min(
                self.options["extra_cut_max_per_round"] - added_this_round,
                self.options["extra_cut_max_total"] - self.stats["extra_cuts_added"],
            ),
        )

    def record(self, label, added):
        self.stats[label + "_cuts_added"] += added
        self.stats["extra_cuts_added"] += added
        if label == "joint":
            self.stats["joint_empty_rounds"] = (
                0 if added else self.stats["joint_empty_rounds"] + 1
            )
            self.stats["joint_empty_rounds_total"] += int(added == 0)
            if self.stats["joint_empty_rounds"] >= self.options["joint_cut_max_empty_rounds"]:
                self.active["joint"] = False
                self.stats["joint_stop_reason"] = "consecutive_no_added_row_rounds"


def _initial_bound_record(ins, options):
    raw = options.get("initial_upper_bound")
    provenance = options.get("initial_upper_bound_provenance")
    if raw is None:
        if provenance is not None:
            raise ValueError("Missing initial upper bound")
        return None
    if (
        isinstance(raw, bool)
        or not isinstance(raw, (int, float))
        or not math.isfinite(raw)
        or not 0.0 <= raw <= 1.0
    ):
        raise ValueError("initial_upper_bound must be finite and in [0,1]")
    if not isinstance(provenance, dict):
        raise ValueError("Missing source for the initial bound")
    if provenance.get("instance_sha256") != ins.digest():
        raise ValueError("Initial upper bound belongs to a different instance")
    if provenance.get("bound_valid") is not True:
        raise ValueError("Invalid initial upper bound")
    if provenance.get("bound_arithmetic") != "numerical_solver_bound":
        raise ValueError("Expected a numerical upper bound")
    if not isinstance(provenance.get("formulation"), str) or not provenance["formulation"]:
        raise ValueError("Initial upper bound needs its formulation name")
    source = provenance.get("source_sha256")
    hashes = list(source.values()) if isinstance(source, dict) else [source]
    if not hashes or any(
        not isinstance(h, str)
        or len(h) != 64
        or any(c not in "0123456789abcdef" for c in h.lower())
        for h in hashes
    ):
        raise ValueError("Initial upper bound needs source SHA256 provenance")
    margin = 1e-7
    effective = min(1.0, math.nextafter(float(raw) + margin, math.inf))
    return dict(
        raw_upper_bound=float(raw),
        effective_upper_bound=effective,
        numerical_safety_margin=margin,
        provenance=copy(provenance),
        bound_arithmetic="numerical_solver_bound",
        exact_upper_bound=False,
    )


def _initial_line_event(ins, options):
    selected = options.get("initial_selected")
    if selected is None:
        return None
    purchases = options.get("initial_y")
    if (
        len(selected) != ins.M
        or len(set(selected)) != ins.M
        or any(type(j) is not int or not 0 <= j < ins.J for j in selected)
        or purchases is None
        or len(purchases) != ins.N
        or any(v not in (0, 1) for v in purchases)
    ):
        raise ValueError("Invalid independently evaluated initial line")
    return dict(
        selected=list(selected),
        objective=sum(purchases) / ins.N,
        time_seconds=0.0,
        upper_bound=1.0,
        operator="external_initial_line",
        objective_source="caller-supplied independently evaluated product line",
        objective_arithmetic="external_independent_validation",
        evaluation_type="completed_portfolio_evaluation",
        online_portfolio_evaluation_complete=True,
    )


def _master_upper_bound(model, status, abort, lower):
    info = dict(
        upper_bound=1.0,
        solver_objbound_raw=None,
        solver_bound_retained=False,
        bound_selection_reason="solver_bound_unavailable",
        bound_read_error=None,
    )
    try:
        raw = float(model.ObjBound)
    except Exception as exc:
        info["bound_read_error"] = type(exc).__name__ + ": " + str(exc)
        return info
    info["solver_objbound_raw"] = raw if math.isfinite(raw) else str(raw)
    if abort not in (None, "wall_budget"):
        info["bound_selection_reason"] = "abnormal_abort_domain_fallback"
    elif status not in core.TRUSTED_BOUND_STATUSES:
        info["bound_selection_reason"] = "untrusted_solver_status_domain_fallback"
    elif not math.isfinite(raw) or raw < 0:
        info["bound_selection_reason"] = "invalid_solver_bound"
    elif lower is not None and raw < lower - 1e-7:
        info["bound_selection_reason"] = "bound_conflicts_with_evaluated_portfolio"
    else:
        info.update(
            upper_bound=min(1.0, raw),
            solver_bound_retained=True,
            bound_selection_reason="trusted_master_bound_after_wall_budget"
            if abort == "wall_budget"
            else "trusted_master_bound_after_solver_return",
        )
    return info


class Geometry:
    def __init__(self, ins, deadline):
        if ins.response != "mpc" or ins.M > 6:
            raise ValueError("Use common equations and M <= 6")
        pair_ins = copy(ins)
        pair_ins.M = 2
        self.data = pg.prepare_pair_geometry(pair_ins, deadline)
        self.ins = ins
        self.deadline = deadline
        self.nu = self.data.metadata["exact_nullity"]
        self.B = [
            [Fraction(0)] * self.nu
            if key is None
            else [self.data.signed_scales[j] * v for v in key]
            for j, key in enumerate(self.data.keys)
        ]
        self.Bfloat = np.asarray(self.B, float).reshape(ins.J, self.nu)
        self.cache = {}
        self.triples_tested = 0
        self.positive_circuits = 0
        self.completion_scans = 0
        self.support_masks = {}

    def triple_mask(self, selected):
        j, k, h = selected
        a, b, c = self.B[j], self.B[k], self.B[h]
        pivot = next(
            (
                (p, q, a[p] * b[q] - a[q] * b[p])
                for p in range(self.nu)
                for q in range(p + 1, self.nu)
                if a[p] * b[q] - a[q] * b[p]
            ),
            None,
        )
        self.triples_tested += 1
        if pivot is None:
            return 0
        p, q, determinant = pivot
        x = (c[p] * b[q] - c[q] * b[p]) / determinant
        y = (a[p] * c[q] - a[q] * c[p]) / determinant
        if x >= 0 or y >= 0 or any(c[t] != x * a[t] + y * b[t] for t in range(self.nu)):
            return 0
        self.positive_circuits += 1
        result = 0
        for n, row in enumerate(self.data.intercepts):
            if n % 32 == 0:
                _check(self.deadline)
            if -x * row[j] - y * row[k] + row[h] >= 0:
                result |= 1 << n
        return result

    def mask(self, selected):
        key = tuple(sorted(set(int(j) for j in selected)))
        if key in self.cache:
            return self.cache[key]
        _check(self.deadline)
        result = 0
        for j in key:
            result |= self.data.zero_masks.get(j, 0)
        for j, k in combinations(key, 2):
            result |= pg.pair_customer_mask(self.data, j, k)
        if len(key) >= 3 and self.nu >= 2:
            for support in combinations(key, 3):
                result |= self.triple_mask(support)
        if len(key) >= 4 and self.nu >= 3:
            from .validation import _rref

            for size in range(4, min(len(key), self.nu + 1) + 1):
                for support in combinations(key, size):
                    _check(self.deadline)
                    if support not in self.support_masks:
                        rows = [
                            [self.B[j][t] for j in support] + [Fraction(0)]
                            for t in range(self.nu)
                        ]
                        rows.append([Fraction(1)] * size + [Fraction(1)])
                        reduced, pivots = _rref(rows, lambda: _check(self.deadline))
                        mask = 0
                        if size not in pivots and len(pivots) == size:
                            alpha = [reduced[i][size] for i in range(size)]
                            if all(a > 0 for a in alpha):
                                for n, row in enumerate(self.data.intercepts):
                                    _check(self.deadline)
                                    if sum(a * row[j] for a, j in zip(alpha, support)) >= 0:
                                        mask |= 1 << n
                        self.support_masks[support] = mask
                    result |= self.support_masks[support]
        _check(self.deadline)
        self.cache[key] = result
        return result

    def completion_scores(self, kept):
        _check(self.deadline)
        kept = tuple(sorted(kept))
        self.completion_scans += 1
        ncustomers, count = self.ins.N, self.ins.J
        base = self.mask(kept)
        coverage = np.tile([(base >> n) & 1 for n in range(ncustomers)], (count, 1)).astype(bool)
        data = self.data
        for h, mask in data.zero_masks.items():
            coverage[h] |= [bool((mask >> n) & 1) for n in range(ncustomers)]
        for j in kept:
            _check(self.deadline)
            if not data.signed_scales[j]:
                continue
            group = data.rays[data.keys[j]]
            opposite = group["negative" if data.signed_scales[j] > 0 else "positive"]
            ids = np.asarray(opposite, dtype=int)
            if not len(ids):
                continue
            lo = np.nextafter(data.lower[:, ids].T + data.lower[:, j], -np.inf)
            hi = np.nextafter(data.upper[:, ids].T + data.upper[:, j], np.inf)
            good = lo >= 0
            for row, n in zip(*np.nonzero(~(good | (hi < 0)))):
                good[row, n] = (
                    data.scaled_intercepts[n][j] + data.scaled_intercepts[n][int(ids[row])] >= 0
                )
            coverage[ids] |= good
        if len(kept) == 2 and self.nu >= 2:
            j, k = kept
            b0, b1 = self.Bfloat[j], self.Bfloat[k]
            pivot = next(
                (
                    (p, q)
                    for p in range(self.nu)
                    for q in range(p + 1, self.nu)
                    if self.B[j][p] * self.B[k][q] - self.B[j][q] * self.B[k][p]
                ),
                None,
            )
            if pivot:
                p, q = pivot
                determinant = b0[p] * b1[q] - b0[q] * b1[p]
                if determinant != 0 and np.isfinite(determinant):
                    x = (self.Bfloat[:, p] * b1[q] - self.Bfloat[:, q] * b1[p]) / determinant
                    y = (b0[p] * self.Bfloat[:, q] - b0[q] * self.Bfloat[:, p]) / determinant
                    residual = np.max(
                        np.abs(self.Bfloat - x[:, None] * b0 - y[:, None] * b1), axis=1
                    )
                    scale = 1 + np.max(np.abs(self.Bfloat), axis=1)
                    ids = np.flatnonzero((x < 1e-10) & (y < 1e-10) & (residual <= 1e-8 * scale))
                    for h in ids:
                        _check(self.deadline)
                        if int(h) in kept:
                            continue
                        mask = self.triple_mask((j, k, int(h)))
                        coverage[int(h)] |= [bool((mask >> n) & 1) for n in range(ncustomers)]
        scores = coverage.sum(axis=1)
        scores[list(kept)] = -1
        return scores


def _seed(ins, deadline, start, options, progress_callback=None):
    geometry = Geometry(ins, deadline)
    best, selected, events, pool = -1, None, [], []
    stats = dict(
        pair_blocks=0,
        pair_candidates=0,
        one_exchanges=0,
        two_exchanges=0,
        improving_one_exchanges=0,
        improving_two_exchanges=0,
    )

    def accept(candidate, operator):
        nonlocal best, selected
        candidate = tuple(sorted(candidate))
        if len(candidate) != ins.M or len(set(candidate)) != ins.M:
            return
        mask = geometry.mask(candidate)
        score = mask.bit_count()
        completed = time.perf_counter()
        if completed >= deadline:
            raise TimeoutError("seed evaluation completed after its deadline")
        if score > best:
            best, selected = score, candidate
            events.append(
                dict(
                    selected=list(candidate),
                    objective=score / ins.N,
                    time_seconds=completed - start,
                    upper_bound=1.0,
                    objective_source="exact support evaluation",
                    objective_arithmetic="exact_rational",
                    evaluation_type="completed_portfolio_evaluation",
                    online_structural_evaluation_complete=True,
                    operator=operator,
                )
            )
            if progress_callback is not None:
                progress_callback(dict(events[-1]))

    accept(tuple(range(ins.M)), "deterministic_fallback")
    search_deadline = min(
        deadline,
        time.perf_counter() + options["pair_fraction"] * (deadline - time.perf_counter()),
    )
    candidates = [(geometry.mask((0, 1)).bit_count(), (0, 1))] if ins.J > 1 else []
    data = geometry.data
    try:
        nonzero = next((j for j, scale in enumerate(data.signed_scales) if scale), None)
        if nonzero is not None:
            for j in data.zero_ids:
                _check(search_deadline)
                candidates.append((data.zero_masks[j].bit_count(), (j, nonzero)))
        for j, k in combinations(data.zero_ids, 2):
            _check(search_deadline)
            candidates.append(((data.zero_masks[j] | data.zero_masks[k]).bit_count(), (j, k)))
            if len(candidates) >= 256:
                candidates = sorted(set(candidates), key=lambda t: (-t[0], t[1]))[
                    : options["pair_pool"]
                ]
        for group in data.rays.values():
            positive = np.asarray(group["positive"], int)
            negative = np.asarray(group["negative"], int)
            if not len(positive) or not len(negative):
                continue
            for first in range(0, len(positive), 32):
                _check(search_deadline)
                pp = positive[first : first + 32]
                scores, _ = pg._opposite_scores(data, pp, negative, ins.N, search_deadline)
                stats["pair_blocks"] += 1
                top = np.argsort(-scores.ravel(), kind="stable")[: options["pair_pool"]]
                for flat in top:
                    row, column = np.unravel_index(int(flat), scores.shape)
                    candidates.append(
                        (int(scores[row, column]), (int(pp[row]), int(negative[column])))
                    )
                candidates = sorted(set(candidates), key=lambda t: (-t[0], t[1]))[
                    : options["pair_pool"]
                ]
    except TimeoutError:
        pass
    candidates = sorted(set(candidates), key=lambda t: (-t[0], t[1]))[: options["pair_pool"]]
    pool = [pair for _, pair in candidates]
    geometry.candidate_pair_pool = tuple(pool)
    stats["pair_candidates"] = len(pool)
    try:
        if ins.M == 1:
            accept((int(np.argmax(geometry.completion_scores(()))),), "singleton_scan")
        else:
            for pair in pool:
                _check(deadline)
                candidate = pair
                while len(candidate) < ins.M:
                    candidate = (
                        *candidate,
                        int(np.argmax(geometry.completion_scores(candidate))),
                    )
                accept(candidate, "pair_seed_and_positive_circuit_completion")
                if best == ins.N:
                    break
        for iteration in range(options["exchange_passes"]):
            if best == ins.N:
                break
            prior = best
            for removed in list(selected):
                _check(deadline)
                kept = tuple(j for j in selected if j != removed)
                candidate = (*kept, int(np.argmax(geometry.completion_scores(kept))))
                old = best
                accept(candidate, "one_product_exchange")
                stats["one_exchanges"] += 1
                stats["improving_one_exchanges"] += int(best > old)
            if options["two_exchange"] and ins.M >= 2:
                for removed in combinations(tuple(selected), 2):
                    kept = tuple(j for j in selected if j not in removed)
                    for pair in pool:
                        _check(deadline)
                        if set(kept).intersection(pair):
                            continue
                        old = best
                        accept((*kept, *pair), "bounded_pool_two_product_exchange")
                        stats["two_exchanges"] += 1
                        stats["improving_two_exchanges"] += int(best > old)
            if best == prior:
                break
    except TimeoutError:
        pass
    mask = geometry.cache[tuple(selected)] if selected is not None else 0
    result = dict(
        method="operator_seed",
        selected=list(selected) if selected else None,
        incumbent=best / ins.N if selected else None,
        lower_bound=best / ins.N if selected else None,
        y=[int((mask >> n) & 1) for n in range(ins.N)],
        upper_bound=1.0,
        certified_optimal=best == ins.N,
        status="optimal" if best == ins.N else "heuristic",
        events=events,
        operator_statistics={
            **stats,
            "mask_cache_entries": len(geometry.cache),
            "triple_tests": geometry.triples_tested,
            "positive_circuits": geometry.positive_circuits,
            "completion_scans": geometry.completion_scans,
        },
        preprocessing=data.metadata,
        elapsed_seconds=time.perf_counter() - start,
        instance=ins.info(),
        config=options,
    )
    return result, geometry


def _solve_master(ins, time_limit=60.0, config=None):
    import gurobipy as gp
    from gurobipy import GRB

    start = time.perf_counter()
    deadline = start + max(0.0, time_limit)
    supplied = dict(config or {})
    environment = supplied.pop("environment", None)
    direct = supplied.pop("direct_start", False)
    progress_callback = supplied.pop("progress_callback", None)
    if progress_callback is not None and not callable(progress_callback):
        raise ValueError("progress_callback must be callable or None")
    incumbent_exchange = supplied.pop("incumbent_exchange", True)
    exchange_max_incumbents = supplied.pop("incumbent_exchange_max_incumbents", 4)
    exchange_fraction = supplied.pop("incumbent_exchange_fraction", 0.1)
    exchange_max_seconds = supplied.pop("incumbent_exchange_max_seconds", 5.0)
    if type(exchange_max_incumbents) is not int or not 0 <= exchange_max_incumbents <= 4:
        raise ValueError("incumbent_exchange_max_incumbents must be an integer in [0,4]")
    if (
        not isinstance(exchange_fraction, (int, float))
        or isinstance(exchange_fraction, bool)
        or not math.isfinite(exchange_fraction)
        or not 0 <= exchange_fraction <= 0.1
    ):
        raise ValueError("incumbent_exchange_fraction must be in [0,.1]")
    if (
        not isinstance(exchange_max_seconds, (int, float))
        or isinstance(exchange_max_seconds, bool)
        or not math.isfinite(exchange_max_seconds)
        or not 0 <= exchange_max_seconds <= 5.0
    ):
        raise ValueError("incumbent_exchange_max_seconds must be in [0,5]")
    exchange_budget = min(
        float(exchange_max_seconds), float(exchange_fraction) * max(0.0, time_limit)
    )
    use_seed = supplied.pop("use_seed", True)
    use_structure = supplied.pop("use_structure", True)
    seed_fraction = supplied.pop("seed_fraction", 0.2)
    seed_max = supplied.pop("seed_max_seconds", 8.0)
    two_exchange = supplied.pop("two_exchange", True)
    root_scan = supplied.pop("root_scan", True)
    capacity_enabled = supplied.pop("capacity_cuts", False)
    joint_enabled = supplied.pop("joint_cuts", False)
    extra_policy = _extra_cut_options(supplied)
    initial_selected = supplied.pop("initial_selected", None)
    initial_y = supplied.pop("initial_y", None)
    initial_bound = _initial_bound_record(ins, supplied)
    supplied.pop("initial_upper_bound", None)
    supplied.pop("initial_upper_bound_provenance", None)
    parameters = {**DEFAULT, **supplied}
    events, geometry, seed, lowdata = [], None, None, None
    best, best_selected, best_y = -1.0, None, None
    best_arithmetic = None
    counters = dict(
        integer_callbacks=0,
        lazy_cuts=0,
        root_cuts=0,
        root_passes=0,
        original_oracle_calls=0,
        rational_evaluations=0,
        witness_reuses=0,
        incumbent_exchange_bases=0,
        incumbent_exchange_candidates=0,
        incumbent_exchange_improvements=0,
        incumbent_exchange_seconds=0.0,
        heuristic_submissions=0,
    )
    exchange_seen = set()
    if use_seed:
        seed_deadline = min(deadline, start + min(seed_max, max(0.0, time_limit) * seed_fraction))
        try:
            seed, geometry = _seed(
                ins,
                seed_deadline,
                start,
                dict(
                    pair_fraction=0.35, pair_pool=12, exchange_passes=2, two_exchange=two_exchange
                ),
                progress_callback=progress_callback,
            )
            events.extend(seed["events"])
            best, best_selected, best_y = seed["incumbent"], seed["selected"], seed["y"]
            best_arithmetic = "exact_rational"
            geometry.deadline = deadline
        except (ValueError, TimeoutError) as exc:
            seed = {"status": "preparation_incomplete", "reason": str(exc)}
    if use_structure and geometry is None and ins.M <= 6:
        try:
            geometry = Geometry(ins, deadline)
        except (ValueError, TimeoutError):
            pass
    lowdim_attempted = False
    lowdim_error = None
    if use_structure and ins.H.shape[1] <= 1:
        lowdim_attempted = True
        try:
            lowdata = ld.prepare_lowdim(ins, deadline)
        except (ValueError, TimeoutError) as exc:
            lowdim_error = type(exc).__name__ + ": " + str(exc)
    if initial_selected is not None:
        if (
            len(initial_selected) != ins.M
            or len(set(initial_selected)) != ins.M
            or any(type(j) is not int or j < 0 or j >= ins.J for j in initial_selected)
            or initial_y is None
            or len(initial_y) != ins.N
            or any(v not in (0, 1) for v in initial_y)
        ):
            raise ValueError("Invalid independently evaluated initial line")
        initial_value = sum(initial_y) / ins.N
        if initial_value > best:
            best, best_selected, best_y = initial_value, list(initial_selected), list(initial_y)
            best_arithmetic = "validated_restart"
    if best == 1.0:
        return dict(
            method="scenario_lbbd",
            status="optimal",
            selected=best_selected,
            incumbent=best,
            y=best_y,
            lower_bound=best,
            upper_bound=best,
            certified_optimal=True,
            events=events,
            seed=seed,
            instance=ins.info(),
            operator_statistics=counters,
            elapsed_seconds=time.perf_counter() - start,
            optimality_source="verified_SOC_one",
            options=dict(
                use_seed=use_seed,
                use_structure=use_structure,
                root_scan=root_scan,
                two_exchange=two_exchange,
                seed_fraction=seed_fraction,
                seed_max_seconds=seed_max,
            ),
            config=parameters,
            solver_called=False,
            bound_valid=True,
            extra_cut_statistics=dict(
                capacity_enabled=capacity_enabled,
                joint_enabled=joint_enabled,
                policy=extra_policy,
                capacity_preparation_calls=0,
                capacity_preparation_cached=False,
                preprocessing_seconds=0.0,
                repair_seconds=0.0,
                separation_seconds=0.0,
                capacity_cuts_added=0,
                joint_cuts_added=0,
                extra_cuts_added=0,
                capacity_applicability="not_prepared_SOC_one",
                joint_applicability="not_prepared_SOC_one",
                stop_reason="verified_SOC_one",
            ),
            customer_indicator_type="continuous_[0,1]",
            incumbent_arithmetic=best_arithmetic,
            incumbent_exchange_options=dict(
                enabled=incumbent_exchange,
                max_incumbents=exchange_max_incumbents,
                budget_seconds=exchange_budget,
            ),
            upper_bound_source="SOC_domain",
            candidate_requires_independent_evaluation=True,
            budget_scope="structural_preprocessing+seed+model_build+search",
            implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        )
    extra_stats = dict(
        capacity_enabled=capacity_enabled,
        joint_enabled=joint_enabled,
        preprocessing_seconds=0.0,
        separation_seconds=0.0,
        repair_seconds=0.0,
        capacity_cuts_added=0,
        joint_cuts_added=0,
        root_extra_passes=0,
        nonroot_extra_passes=0,
        root_bound_first=None,
        root_bound_last=None,
        exact_witness_repairs=0,
        witness_repair_skips=0,
        cut_samples=[],
        root_node_observations=0,
        enabled_but_unsupported=False,
        capacity_preparation_calls=0,
        capacity_preparation_cached=False,
        capacity_applicability="disabled_by_configuration",
        capacity_exact_dimension=int(lowdata.d)
        if lowdata is not None
        else (int(geometry.nu) if geometry is not None else None),
        capacity_preparation_error=None,
        lowdim_preparation_error=lowdim_error,
        joint_applicability="disabled_by_configuration",
        optional_failures=[],
        repair_stop_reason=None,
        preprocessing_stop_reason=None,
        separation_rounds=[],
    )
    gate = _ExtraCutGate(extra_policy, extra_stats)
    capacity = joint = None
    prep_start = time.perf_counter()
    prep_deadline = min(deadline, prep_start + extra_policy["extra_cut_preprocessing_seconds"])
    if capacity_enabled:
        from .capacity_cuts import CapacityCuts

        try:
            if lowdata is None and not lowdim_attempted and ins.H.shape[1] <= 1:
                lowdim_attempted = True
                _check(prep_deadline)
                lowdata = ld.prepare_lowdim(ins, prep_deadline)
                extra_stats["capacity_exact_dimension"] = int(lowdata.d)
            reason = _capacity_applicability(ins, lowdata)
            if (
                reason == "exact_lowdim_data_unavailable"
                and geometry is not None
                and geometry.nu > 1
            ):
                reason = "exact_dimension_not_zero_or_one"
            extra_stats["capacity_applicability"] = reason
            if reason == "exact_dimension_zero_or_one":
                _check(prep_deadline)
                extra_stats["capacity_preparation_calls"] += 1
                capacity = CapacityCuts(ins, lowdata, prep_deadline)
                extra_stats["capacity_preparation_cached"] = True
                extra_stats["capacity_applicability"] = capacity.stats["applicability"]
                gate.active["capacity"] = bool(capacity.rows)
                if not capacity.rows:
                    extra_stats["capacity_stop_reason"] = (
                        "no_eligible_customers_after_singleton_exclusion"
                    )
            else:
                extra_stats["enabled_but_unsupported"] = True
                extra_stats["capacity_stop_reason"] = reason
        except (TimeoutError, ValueError) as exc:
            capacity = None
            extra_stats["enabled_but_unsupported"] = True
            extra_stats["capacity_preparation_error"] = type(exc).__name__ + ": " + str(exc)
            extra_stats["capacity_applicability"] = "preparation_incomplete_no_cuts"
            extra_stats["capacity_stop_reason"] = (
                "preprocessing_budget" if isinstance(exc, TimeoutError) else "preparation_refused"
            )
    if joint_enabled:
        from .joint_cuts import JointCuts
        from .witness import exact_support

        try:
            _check(prep_deadline)
            joint = JointCuts(
                ins,
                deadline,
                options=dict(
                    max_customers=extra_policy["joint_cut_max_customers"],
                    max_witnesses_per_customer=extra_policy[
                        "joint_cut_max_witnesses_per_customer"
                    ],
                    max_rows=extra_policy["joint_cut_max_witnesses_per_block"],
                    max_blocks=extra_policy["joint_cut_max_blocks"],
                    total_seconds=extra_policy["extra_cut_seconds"],
                ),
            )
            gate.active["joint"] = True
            extra_stats["joint_applicability"] = "exact_full_catalog_witness_pool"
        except (TimeoutError, ValueError) as exc:
            joint = None
            extra_stats["joint_applicability"] = "preparation_incomplete_no_cuts"
            extra_stats["joint_stop_reason"] = (
                "preprocessing_budget" if isinstance(exc, TimeoutError) else "preparation_refused"
            )
            extra_stats["optional_failures"].append(type(exc).__name__ + ": " + str(exc))
    extra_stats["preprocessing_seconds"] = time.perf_counter() - prep_start
    if time.perf_counter() >= prep_deadline:
        extra_stats["preprocessing_stop_reason"] = "preprocessing_budget"

    if joint is not None:
        repair_start = time.perf_counter()
        init_deadline = min(deadline, repair_start + extra_policy["extra_cut_repair_seconds"])
        try:
            for n in range(ins.N):
                _check(init_deadline)
                if lowdata is not None:
                    for interval in (0, len(lowdata.customers[n].groups)):
                        _check(init_deadline)
                        joint.add_witness(
                            n,
                            ld.interval_support(lowdata, n, interval),
                            dict(
                                kind="lowdim_interval",
                                customer=n,
                                interval=interval,
                                instance_sha256=joint.digest,
                                full_catalog=True,
                            ),
                        )
                elif geometry is not None:
                    good, cert = exact_support(ins, geometry, n, deadline=init_deadline)
                    joint.add_witness(n, good, cert)
                    extra_stats["exact_witness_repairs"] += 1
        except TimeoutError:
            extra_stats["witness_repair_skips"] += 1
            extra_stats["repair_stop_reason"] = "witness_repair_budget"
        except ValueError as exc:
            extra_stats["optional_failures"].append(type(exc).__name__ + ": " + str(exc))
        finally:
            extra_stats["repair_seconds"] += time.perf_counter() - repair_start
        if lowdata is None and geometry is None:
            gate.active["joint"] = False
            extra_stats["joint_applicability"] = "exact_witness_source_unavailable"
            extra_stats["joint_stop_reason"] = "exact_witness_source_unavailable"
    extra_keys = set()
    m = gp.Model("scenario_lbbd", env=environment)
    for key, value in parameters.items():
        m.setParam(key, value)
    m.Params.LazyConstraints = 1
    m.Params.PreCrush = 1
    z = m.addVars(ins.J, vtype=GRB.BINARY, name="z")
    y = m.addVars(ins.N, lb=0.0, ub=1.0, vtype=GRB.CONTINUOUS, name="y")
    zv, yv = list(z.values()), list(y.values())
    m.addConstr(gp.quicksum(zv) == ins.M)
    m.setObjective(gp.quicksum(yv) / ins.N, GRB.MAXIMIZE)
    if initial_bound is not None:
        if best_selected is not None and initial_bound["effective_upper_bound"] < best - 1e-7:
            raise ValueError("External initial upper bound conflicts with evaluated portfolio")

        m.addConstr(
            gp.quicksum(yv) / ins.N <= initial_bound["effective_upper_bound"],
            name="external_full_instance_upper_bound",
        )
    for n in range(ins.N):
        if np.max(np.abs(ins.Q @ ins.u0[n] - ins.R[n])) <= 1e-8:
            good = np.flatnonzero(ins.S @ ins.u0[n] >= -1e-7)
            m.addConstr(y[n] <= gp.quicksum(z[int(j)] for j in good))
    if best_selected is not None:
        chosen = set(best_selected)
        for j in range(ins.J):
            z[j].Start = int(j in chosen)
        for n in range(ins.N):
            y[n].Start = best_y[n]
    oracle_cache, witness_pool = {}, [[] for _ in range(ins.N)]
    abort = None

    def accept_mask(candidate, mask, operator, completed):
        nonlocal best, best_selected, best_y, best_arithmetic
        value = mask.bit_count() / ins.N
        if value <= best:
            return False
        best, best_selected = value, list(candidate)
        best_y = [int((mask >> n) & 1) for n in range(ins.N)]
        best_arithmetic = "exact_rational"
        event = dict(
            selected=list(candidate),
            objective=value,
            time_seconds=completed - start,
            upper_bound=1.0,
            objective_source="exact line evaluation",
            objective_arithmetic="exact_rational",
            evaluation_type="completed_portfolio_evaluation",
            online_structural_evaluation_complete=True,
            operator=operator,
        )
        events.append(event)
        if progress_callback is not None:
            progress_callback(dict(event))
        return True

    def improve_incumbent(model):
        if (
            not incumbent_exchange
            or not two_exchange
            or not use_structure
            or geometry is None
            or best_selected is None
            or ins.M < 2
            or ins.J - ins.M < 2
            or best == 1.0
            or len(exchange_seen) >= exchange_max_incumbents
            or counters["incumbent_exchange_seconds"] >= exchange_budget
        ):
            return
        base = tuple(sorted(best_selected))
        pool = getattr(geometry, "candidate_pair_pool", ())
        if base in exchange_seen or not pool:
            return
        exchange_seen.add(base)
        counters["incumbent_exchange_bases"] += 1
        exchange_start = time.perf_counter()
        local_deadline = min(
            deadline, exchange_start + exchange_budget - counters["incumbent_exchange_seconds"]
        )
        prior_deadline = geometry.deadline
        geometry.deadline = local_deadline
        improved = False
        checked = set()
        try:
            for removed in combinations(base, 2):
                kept = tuple(j for j in base if j not in removed)
                for pair in pool:
                    _check(local_deadline)

                    if set(pair).intersection(base):
                        continue
                    candidate = tuple(sorted((*kept, *pair)))
                    if (
                        len(candidate) != ins.M
                        or len(set(candidate)) != ins.M
                        or candidate in checked
                    ):
                        continue
                    checked.add(candidate)
                    mask = geometry.mask(candidate)
                    completed = time.perf_counter()
                    if completed >= local_deadline:
                        raise TimeoutError("incumbent exchange evaluation completed too late")
                    counters["incumbent_exchange_candidates"] += 1
                    if accept_mask(candidate, mask, "incumbent_two_product_exchange", completed):
                        improved = True
                        counters["incumbent_exchange_improvements"] += 1
                    if best == 1.0:
                        break
                if best == 1.0:
                    break
        except TimeoutError:
            pass
        finally:
            geometry.deadline = prior_deadline
            counters["incumbent_exchange_seconds"] += time.perf_counter() - exchange_start
        _check(deadline)
        if improved:
            chosen = set(best_selected)
            model.cbSetSolution(zv, [int(j in chosen) for j in range(ins.J)])
            model.cbSetSolution(yv, best_y)
            counters["heuristic_submissions"] += 1

    def feed_exact_witness(n, good=None, interval=None, numerical=None):
        if joint is None or not gate.active["joint"]:
            return
        if len(joint.by_customer[n]) >= extra_policy["joint_cut_max_witnesses_per_customer"]:
            extra_stats["witness_repair_skips"] += 1
            return
        if extra_stats["repair_seconds"] >= extra_policy["extra_cut_repair_seconds"]:
            extra_stats["repair_stop_reason"] = "witness_repair_budget"
            return
        began = time.perf_counter()
        local_deadline = min(
            deadline,
            began
            + min(0.12, extra_policy["extra_cut_repair_seconds"] - extra_stats["repair_seconds"]),
        )
        try:
            _check(local_deadline)
            if interval is not None:
                joint.add_witness(
                    n,
                    good,
                    dict(
                        kind="lowdim_interval",
                        customer=n,
                        interval=int(interval),
                        instance_sha256=joint.digest,
                        full_catalog=True,
                    ),
                )
            elif geometry is not None:
                good, cert = exact_support(ins, geometry, n, numerical, deadline=local_deadline)
                joint.add_witness(n, good, cert)
                extra_stats["exact_witness_repairs"] += 1
        except TimeoutError:
            extra_stats["witness_repair_skips"] += 1
        except ValueError as exc:
            extra_stats["optional_failures"].append(type(exc).__name__ + ": " + str(exc))
        finally:
            extra_stats["repair_seconds"] += time.perf_counter() - began

    def extra_separate(model, zvalue, claimed, root):
        labels = gate.eligible(root)
        if not labels:
            return
        round_key = "root_extra_passes" if root else "nonroot_extra_passes"
        extra_stats[round_key] += 1
        began = time.perf_counter()
        local_deadline = min(
            deadline,
            began
            + min(0.35, extra_policy["extra_cut_seconds"] - extra_stats["separation_seconds"]),
        )
        round_added = 0
        record = dict(
            root=bool(root), round=extra_stats[round_key], capacity_added=0, joint_added=0
        )
        try:
            for label in labels:
                adapter = capacity if label == "capacity" else joint
                room = gate.room(round_added)
                if not room or time.perf_counter() >= local_deadline:
                    break
                added = 0
                try:
                    rows = adapter.separate(
                        zvalue, claimed, max_cuts=room, deadline=local_deadline
                    )
                except TimeoutError:
                    rows = []
                except ValueError as exc:
                    gate.active[label] = False
                    extra_stats[label + "_stop_reason"] = "optional_separation_refused"
                    extra_stats["optional_failures"].append(type(exc).__name__ + ": " + str(exc))
                    rows = []
                for row in rows[:room]:
                    if (
                        not gate.room(round_added + added)
                        or time.perf_counter() >= local_deadline
                    ):
                        break
                    yy = {int(n): int(v) for n, v in row["y"].items()}
                    zz = {int(j): int(v) for j, v in row["z"].items()}
                    rhs = int(row["rhs"])
                    if any(
                        v != int(v)
                        for v in list(row["y"].values()) + list(row["z"].values()) + [row["rhs"]]
                    ):
                        raise ValueError(
                            "nonintegral cut export requires explicit outward conversion"
                        )
                    key = (tuple(sorted(yy.items())), tuple(sorted(zz.items())), rhs)
                    if key in extra_keys:
                        continue
                    lhs = sum(v * claimed[n] for n, v in yy.items()) + sum(
                        v * zvalue[j] for j, v in zz.items()
                    )
                    if lhs - rhs <= 1e-6:
                        continue
                    model.cbCut(
                        gp.quicksum(v * y[n] for n, v in yy.items())
                        + gp.quicksum(v * z[j] for j, v in zz.items())
                        <= rhs
                    )
                    extra_keys.add(key)
                    added += 1
                    if len(extra_stats["cut_samples"]) < 100:
                        extra_stats["cut_samples"].append(row)
                gate.record(label, added)
                round_added += added
                record[label + "_added"] = added
        except TimeoutError:
            pass
        finally:
            elapsed = time.perf_counter() - began
            extra_stats["separation_seconds"] += elapsed
            record["seconds"] = elapsed
            record["joint_empty_rounds"] = extra_stats["joint_empty_rounds"]
            extra_stats["separation_rounds"].append(record)
            gate.eligible(root)

    def callback(model, where):
        nonlocal best, best_selected, best_y, best_arithmetic, abort

        if abort is not None:
            model.terminate()
            return
        try:
            _check(deadline)
            integer = where == GRB.Callback.MIPSOL
            node = (
                where == GRB.Callback.MIPNODE
                and model.cbGet(GRB.Callback.MIPNODE_STATUS) == GRB.OPTIMAL
            )
            root = node and model.cbGet(GRB.Callback.MIPNODE_NODCNT) == 0
            if root:
                root_bound = min(1.0, float(model.cbGet(GRB.Callback.MIPNODE_OBJBND)))
                extra_stats["root_node_observations"] += 1
                if extra_stats["root_bound_first"] is None:
                    extra_stats["root_bound_first"] = root_bound
                extra_stats["root_bound_last"] = root_bound
            fractional = (
                lowdata is not None and root_scan and root and counters["root_passes"] < 10
            )
            extra_node = node and bool(gate.eligible(root))
            if not integer and not fractional and not extra_node:
                return
            zvalue = np.asarray(model.cbGetSolution(zv) if integer else model.cbGetNodeRel(zv))
            claimed = np.asarray(model.cbGetSolution(yv) if integer else model.cbGetNodeRel(yv))
            if fractional or extra_node:
                if fractional:
                    counters["root_passes"] += 1
                    for n in range(ins.N):
                        _check(deadline)
                        value, interval = ld.scan_fractional(lowdata, zvalue, n)
                        good = ld.interval_support(lowdata, n, interval)
                        feed_exact_witness(n, good=good, interval=interval)
                        if claimed[n] > value + 1e-7:
                            model.cbCut(y[n] <= gp.quicksum(z[int(j)] for j in good))
                            counters["root_cuts"] += 1
                if extra_node:
                    extra_separate(model, zvalue, claimed, root)
                return
            selected = tuple(np.flatnonzero(zvalue > 0.5).tolist())
            if len(selected) != ins.M or np.max(np.abs(zvalue - np.rint(zvalue))) > 1e-5:
                raise RuntimeError("invalid integer portfolio")
            counters["integer_callbacks"] += 1

            integer_z = np.zeros(ins.J)
            integer_z[list(selected)] = 1.0
            mask = None
            if use_structure and geometry is not None:
                mask = geometry.mask(selected)
                counters["rational_evaluations"] += 1
            checked_y = [None] * ins.N
            for n in range(ins.N):
                _check(deadline)
                if lowdata is not None:
                    value, interval = ld.scan_fractional(lowdata, integer_z, n)
                    checked_y[n] = int(value > 0.5)
                    if claimed[n] > 1e-7 and value < 0.5:
                        good = ld.interval_support(lowdata, n, interval)
                        feed_exact_witness(n, good=good, interval=interval)
                        model.cbLazy(y[n] <= gp.quicksum(z[int(j)] for j in good))
                        counters["lazy_cuts"] += 1
                    continue
                if mask is not None:
                    checked_y[n] = int((mask >> n) & 1)
                    if checked_y[n] or claimed[n] <= 1e-7:
                        continue
                reused = next(
                    (good for good in witness_pool[n] if not any(good[j] for j in selected)), None
                )
                if reused is not None:
                    counters["witness_reuses"] += 1
                    checked_y[n] = 0
                    if claimed[n] > 1e-7:
                        model.cbLazy(
                            y[n] <= gp.quicksum(z[int(j)] for j in np.flatnonzero(reused))
                        )
                        counters["lazy_cuts"] += 1
                    continue
                key = (selected, n)
                if key not in oracle_cache:
                    counters["original_oracle_calls"] += 1
                    oracle_cache[key] = core.evaluate_customer(
                        ins, selected, n, time_limit=max(0.001, deadline - time.perf_counter())
                    )
                response = oracle_cache[key]
                _check(deadline)
                if (
                    response["status"]
                    in ("unbounded_witness_budget_exhausted", "oracle_status_1")
                    or response.get("witness_solver_status") == 1
                ):
                    raise TimeoutError("Customer test reached its time limit")
                if response["guaranteed"] is None:
                    raise RuntimeError("unresolved original-space oracle")
                if mask is not None and bool(response["guaranteed"]) != bool((mask >> n) & 1):
                    raise RuntimeError(
                        "numerical oracle conflicts with exact structural customer value"
                    )
                checked_y[n] = int(response["guaranteed"])
                if not response["guaranteed"]:
                    if not response.get("witness_validated"):
                        raise RuntimeError(
                            f"Customer {n} has no separating scenario ({response['status']})"
                        )
                    good = ins.S @ np.asarray(response["witness"]) >= -1e-7
                    if any(good[j] for j in selected):
                        raise RuntimeError("witness failed to separate")
                    witness_pool[n].append(good)
                    feed_exact_witness(n, numerical=response["witness"])
                    if claimed[n] > 1e-7:
                        model.cbLazy(y[n] <= gp.quicksum(z[int(j)] for j in np.flatnonzero(good)))
                        counters["lazy_cuts"] += 1
            if all(value is not None for value in checked_y):
                value = sum(checked_y) / ins.N
                completed = time.perf_counter()
                if completed >= deadline:
                    raise TimeoutError("integer line evaluation completed after deadline")
                if value > best:
                    best, best_selected, best_y = value, list(selected), checked_y
                    best_arithmetic = (
                        "exact_rational"
                        if mask is not None or lowdata is not None
                        else "numerical_primal_oracle"
                    )
                    events.append(
                        dict(
                            selected=list(selected),
                            objective=value,
                            time_seconds=completed - start,
                            upper_bound=1.0,
                            objective_source="completed structural or original-space oracle",
                            objective_arithmetic=best_arithmetic,
                            evaluation_type="completed_portfolio_evaluation",
                            online_structural_evaluation_complete=best_arithmetic
                            == "exact_rational",
                            online_portfolio_evaluation_complete=True,
                        )
                    )
                    if progress_callback is not None:
                        progress_callback(dict(events[-1]))
                improve_incumbent(model)
        except TimeoutError:
            abort = "wall_budget"
            model.terminate()
        except Exception:
            abort = "callback_failure:" + traceback.format_exc()
            model.terminate()

    remaining = deadline - time.perf_counter()
    if remaining > 0:
        m.Params.TimeLimit = remaining
        m.optimize(callback)
        status = int(m.Status)
        bound_info = _master_upper_bound(
            m, status, abort, best if best_selected is not None else None
        )
        if direct and abort == "wall_budget":
            bound_info.update(
                upper_bound=1.0,
                solver_bound_retained=False,
                bound_selection_reason="direct_time_limit",
            )
        upper = bound_info["upper_bound"]
        if bound_info["bound_selection_reason"] == "bound_conflicts_with_evaluated_portfolio":
            abort = "bound_conflicts_with_evaluated_portfolio"
        elif bound_info["bound_selection_reason"] == "invalid_solver_bound":
            abort = "invalid_or_conflicting_raw_upper_bound"
    else:
        status, upper, abort = 11, 1.0, "build_wall_budget"
        bound_info = dict(
            upper_bound=1.0,
            solver_objbound_raw=None,
            solver_bound_retained=False,
            bound_selection_reason="solver_not_started",
            bound_read_error=None,
        )
    certified = abort is None and (
        best == 1.0
        or (
            status == GRB.OPTIMAL
            and bound_info["solver_bound_retained"]
            and best_selected is not None
            and abs(upper - best) <= 1e-7
        )
    )
    result = dict(
        method="scenario_lbbd",
        status="optimal" if certified else "time_limit_or_interrupted",
        solver_status=status,
        selected=best_selected,
        incumbent=best if best_selected else None,
        y=best_y,
        lower_bound=best if best_selected else None,
        upper_bound=upper,
        certified_optimal=certified,
        events=events,
        abort_reason=abort,
        seed=seed,
        operator_statistics=counters,
        instance=ins.info(),
        config=parameters,
        options=dict(
            use_seed=use_seed,
            use_structure=use_structure,
            root_scan=root_scan,
            two_exchange=two_exchange,
            seed_fraction=seed_fraction,
            seed_max_seconds=seed_max,
        ),
        elapsed_seconds=time.perf_counter() - start,
        solver_called=remaining > 0,
        incumbent_arithmetic=best_arithmetic,
        incumbent_exchange_options=dict(
            enabled=incumbent_exchange,
            max_incumbents=exchange_max_incumbents,
            budget_seconds=exchange_budget,
        ),
        customer_indicator_type="continuous_[0,1]",
        bound_valid=True,
        upper_bound_source="SOC_domain" if upper == 1.0 else "numerical_scenario_master_bound",
        implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    extra_stats["capacity_adapter"] = capacity.stats if capacity is not None else None
    extra_stats["capacity_supports"] = capacity.support_registry if capacity is not None else None
    extra_stats["joint_adapter"] = joint.stats if joint is not None else None
    if joint is not None:
        extra_stats["joint_witness_registry"] = joint.registry
    if extra_stats["stop_reason"] is None:
        extra_stats["stop_reason"] = (
            "solver_return_before_optional_cap"
            if any(gate.active.values())
            else "all_optional_families_inactive"
        )
    for label, enabled in (("capacity", capacity_enabled), ("joint", joint_enabled)):
        if extra_stats[label + "_stop_reason"] is None:
            extra_stats[label + "_stop_reason"] = (
                extra_stats["stop_reason"] if enabled else "disabled_by_configuration"
            )
    extra_stats["preprocessing_budget_overrun_seconds"] = max(
        0.0,
        extra_stats["preprocessing_seconds"] - extra_policy["extra_cut_preprocessing_seconds"],
    )
    extra_stats["repair_budget_overrun_seconds"] = max(
        0.0, extra_stats["repair_seconds"] - extra_policy["extra_cut_repair_seconds"]
    )
    extra_stats["separation_budget_overrun_seconds"] = max(
        0.0, extra_stats["separation_seconds"] - extra_policy["extra_cut_seconds"]
    )
    result["extra_cut_statistics"] = extra_stats
    result.update(bound_info)
    m.dispose()
    return result


def solve_catalog(ins, time_limit=60.0, config=None):
    start = time.perf_counter()
    default = list(range(ins.M))
    captured = []
    options = dict(config or {})
    external = options.pop("progress_callback", None)
    initial_bound = _initial_bound_record(ins, options)
    initial_line = _initial_line_event(ins, options)
    if (
        initial_bound is not None
        and initial_line is not None
        and initial_bound["effective_upper_bound"] < initial_line["objective"] - 1e-7
    ):
        raise ValueError(
            "External initial upper bound conflicts with independently evaluated initial line"
        )
    offset = 0.0

    def progress(event):
        detached = dict(event)
        detached["selected"] = list(event["selected"])
        detached["time_seconds"] = float(event["time_seconds"]) + offset
        detached["within_api_budget"] = detached["time_seconds"] <= time_limit
        captured.append(detached)
        if external is not None:
            try:
                external({**detached, "selected": list(detached["selected"])})
            except Exception as exc:
                raise RuntimeError("progress_callback failed") from exc

    try:
        if (
            not isinstance(time_limit, (int, float))
            or isinstance(time_limit, bool)
            or not math.isfinite(time_limit)
        ):
            raise ValueError("time_limit must be finite")
        if external is not None and not callable(external):
            raise ValueError("progress_callback must be callable or None")
        if initial_line is not None:
            progress(initial_line)
        options["progress_callback"] = progress
        offset = time.perf_counter() - start
        result = _solve_master(ins, max(0.0, time_limit - offset), options)

        result["events"] = captured
    except Exception:
        best = max(captured, key=lambda event: event["objective"], default=None)
        result = dict(
            method="scenario_lbbd",
            status="interrupted",
            selected=list(best["selected"]) if best else default,
            incumbent=best["objective"] if best else 0.0,
            lower_bound=best["objective"] if best else 0.0,
            incumbent_arithmetic=best.get("objective_arithmetic")
            if best
            else "universal_feasible_lower_bound",
            returned_evaluation_type="completed_portfolio_evaluation"
            if best
            else "feasible_lower_bound_only",
            upper_bound=1.0,
            upper_bound_source="SOC_domain_after_exception",
            bound_valid=True,
            certified_optimal=False,
            events=captured,
            abort_reason=traceback.format_exc(),
            solver_called=None,
            instance=ins.info(),
        )

    prior = max(captured, key=lambda event: event["objective"], default=None)
    if prior is not None and (
        result.get("lower_bound") is None or prior["objective"] > result["lower_bound"]
    ):
        result.update(
            selected=list(prior["selected"]),
            incumbent=prior["objective"],
            lower_bound=prior["objective"],
            y=None,
            incumbent_arithmetic=prior.get("objective_arithmetic"),
            returned_evaluation_type="completed_portfolio_evaluation",
        )
    if result.get("selected") is None:
        result.update(
            selected=default,
            incumbent=0.0,
            lower_bound=0.0,
            y=None,
            incumbent_arithmetic="universal_feasible_lower_bound",
            returned_evaluation_type="feasible_lower_bound_only",
            certified_optimal=False,
        )
    else:
        result.setdefault("returned_evaluation_type", "completed_portfolio_evaluation")
    upper = result.get("upper_bound")
    if (
        not isinstance(upper, (int, float))
        or not math.isfinite(upper)
        or not 0 <= upper <= 1
        or upper < result["lower_bound"] - 1e-7
    ):
        result.update(
            upper_bound=1.0,
            upper_bound_source="SOC_domain_after_invalid_bound",
            certified_optimal=False,
            abort_reason="invalid_or_conflicting_raw_upper_bound",
        )
    if initial_bound is not None:
        cap = initial_bound["effective_upper_bound"]
        if cap < result["lower_bound"] - 1e-7:
            raise ValueError(
                "External initial upper bound conflicts with evaluated returned portfolio"
            )
        result["master_upper_bound"] = result["upper_bound"]
        result["initial_upper_bound_info"] = initial_bound
        if cap < result["upper_bound"]:
            result["upper_bound"] = cap
            result["upper_bound_source"] = "external_full_instance_numerical_bound"
        result["external_upper_bound_retained"] = True
    else:
        result["initial_upper_bound_info"] = None
        result["external_upper_bound_retained"] = False
    result.update(
        method="scenario_lbbd",
        customer_indicator_type="continuous_[0,1]",
        implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        bound_arithmetic="universal_SOC_domain"
        if result["upper_bound"] == 1.0
        else "numerical_solver_bound",
        elapsed_seconds=time.perf_counter() - start,
        api_time_limit_seconds=time_limit,
        api_offset_seconds=offset,
        absolute_gap=max(0.0, result["upper_bound"] - result["lower_bound"]),
        progress_callback_supplied=external is not None,
        progress_events_completed=len(captured),
        exact_upper_bound=False,
    )
    return result
