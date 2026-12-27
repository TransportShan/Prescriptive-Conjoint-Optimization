import hashlib
import math
import time
from numbers import Integral, Real
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .catalog import solve_catalog
from .model import Instance
from .pairs import solve_pair_geometry
from .validation import LineEvaluator

TOLERANCE = 2e-7


def relative_gap(lower, upper):
    return max(0.0, upper - lower) / upper if upper > 0 else 0.0


def integer(value, name, lo, hi):
    if isinstance(value, bool) or not isinstance(value, Integral) or not lo <= value <= hi:
        raise ValueError(f"{name} must be an integer between {lo} and {hi}")
    return int(value)


def seconds(value, name):
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a positive number of seconds")
    return float(value)


def make_instance(name, Q, R, levels, M):
    levels = tuple(integer(i, "level count", 1, 200000) for i in levels)
    if not levels or math.prod(levels) > 200000:
        raise ValueError("Specify attribute levels for a catalog of at most 200000 products")
    if np.iscomplexobj(Q) or np.iscomplexobj(R):
        raise ValueError("Q and R must be real")
    Q, R = np.asarray(Q, dtype=float), np.asarray(R, dtype=float)
    if Q.ndim != 2 or not Q.size or Q.shape[1] != sum(levels):
        raise ValueError("Expected a nonempty K by sum(levels) matrix Q")
    if R.ndim != 2 or not R.size or R.shape[1] != len(Q):
        raise ValueError("Expected an N by K response matrix R")
    if not np.array_equal(Q, np.rint(Q)) or np.abs(Q).max() > 2**31:
        raise ValueError("Q needs integer entries of magnitude at most 2^31")
    return Instance(name, levels, M, Q, R)


def verify(ins, candidate, deadline):
    if candidate is None or time.perf_counter() >= deadline:
        return None
    try:
        return LineEvaluator(ins, deadline).evaluate([int(i) for i in candidate])
    except TimeoutError:
        return None


def bounds(check, upper):
    lower = check["objective"] if check else 0.0
    if not math.isfinite(upper) or not 0 <= upper <= 1 or upper < lower - 1e-7:
        raise ArithmeticError(f"Conflicting bounds {lower} and {upper}")
    return lower, max(upper, lower)


def solve(
    Q,
    R,
    levels,
    M,
    *,
    name="instance",
    route=None,
    threads=1,
    time_limit=3600.0,
    slot_seconds=None,
    seed=0,
):
    started = time.perf_counter()
    time_limit = seconds(time_limit, "time_limit")
    deadline = started + time_limit
    M = integer(M, "M", 1, 6)
    threads = integer(threads, "threads", 1, 6)
    seed = integer(seed, "seed", 0, 2000000000)
    if route is None:
        route = "pairs" if M == 2 else "lbbd" if M <= 3 else "hybrid"
    if route not in ("pairs", "lbbd", "hybrid") or (route == "pairs" and M != 2):
        raise ValueError("Use pairs for M=2, or choose lbbd or hybrid")
    if route == "hybrid":
        if slot_seconds is None:
            slot_seconds = 600 if M >= 4 else 300
        slot_seconds = seconds(slot_seconds, "slot_seconds")
    elif slot_seconds not in (None, 0):
        raise ValueError("The slot limit applies to the hybrid route")
    with threadpool_limits(limits=1):
        ins = make_instance(name, Q, R, levels, M)
        reserve = min(30.0, max(3.0, 0.04 * time_limit), 0.2 * time_limit)
        stages = {}
        check, upper = None, 1.0
        if route == "pairs":
            raw = solve_pair_geometry(
                ins, max(0.0, deadline - time.perf_counter() - reserve), config={"block_size": 64}
            )
            stages["pairs"] = {
                "status": raw["status"],
                "seconds": raw["elapsed_seconds"],
                "evaluated": int(raw.get("pairs_scored", 0)),
            }
            check = verify(ins, raw["selected"], deadline)
            if check and raw["certified_optimal"]:
                if check["objective"] != raw["incumbent"]:
                    raise ArithmeticError("Pair search and exact evaluation disagree")
                upper = check["objective"]
        elif time.perf_counter() < deadline:
            import gurobipy as gp

            with gp.Env(params={"OutputFlag": 0}) as env:
                if route == "hybrid":
                    from .slots import initialize

                    cap = min(
                        slot_seconds, max(0.0, deadline - time.perf_counter() - min(5.0, reserve))
                    )
                    if cap > 0:
                        info = initialize(ins, env, cap, threads, seed)
                        on_time = info["seconds"] <= cap and time.perf_counter() <= deadline
                        if on_time:
                            check = info["validation"]
                            if info["upper_bound"] is not None:
                                upper = info["upper_bound"]
                        stages["slots"] = dict(
                            seconds=info["seconds"],
                            solver_status=info["status"],
                            lower_bound=check["objective"] if check else 0.0,
                            upper_bound=upper,
                            verified=check is not None,
                            within_limit=on_time,
                        )

                lower, upper = bounds(check, upper)
                remaining = deadline - time.perf_counter()
                if (
                    route == "lbbd" or (upper - lower > TOLERANCE and remaining > 10.0)
                ) and remaining > reserve:
                    new_check, new_upper, detail = search(
                        ins, env, route, check, upper, deadline, reserve, threads, seed
                    )
                    stages["lbbd"] = detail
                    upper = min(upper, new_upper)
                    if new_check and new_check["objective"] >= lower:
                        check = new_check

        lower, upper = bounds(check, upper)
        elapsed = time.perf_counter() - started
        closed = check is not None and upper - lower <= TOLERANCE and elapsed <= time_limit
        return dict(
            case_id=ins.name,
            instance_sha256=ins.digest(),
            N=ins.N,
            M=M,
            K=ins.K,
            route=route,
            threads=threads,
            seed=seed,
            time_limit=time_limit,
            slot_seconds=slot_seconds or 0,
            seconds=elapsed,
            status="closed" if closed else "open" if check else "no_verified_line",
            within_limit=elapsed <= time_limit,
            closed=closed,
            selected=check["selected"] if check else None,
            buyers=check["customers_bought"] if check else None,
            purchases=check["purchases"] if check else None,
            lower_bound=lower,
            upper_bound=upper,
            absolute_gap=upper - lower,
            gap=relative_gap(lower, upper),
            stages=stages,
        )


def search(ins, environment, route, check, upper, deadline, reserve, threads, seed):
    hybrid = route == "hybrid"
    options = dict(
        environment=environment,
        Threads=threads,
        Seed=seed,
        OutputFlag=0,
        direct_start=not hybrid,
        capacity_cuts=hybrid,
        joint_cuts=hybrid,
    )
    if hybrid:
        options["OptimalityTol"] = 1e-8
    if check:
        options.update(
            initial_selected=check["selected"], initial_y=list(map(int, check["purchases"]))
        )
    if upper < 1.0:
        source = Path(__file__).with_name("slots.py")
        options.update(
            initial_upper_bound=upper,
            initial_upper_bound_provenance=dict(
                instance_sha256=ins.digest(),
                formulation="activated_slots",
                bound_valid=True,
                source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                bound_arithmetic="numerical_solver_bound",
            ),
        )

    raw = solve_catalog(ins, max(0.0, deadline - time.perf_counter() - reserve), options)
    if raw.get("abort_reason") not in (None, "wall_budget", "build_wall_budget"):
        raise RuntimeError(raw["abort_reason"])
    on_time = time.perf_counter() <= deadline
    upper = raw["upper_bound"] if on_time and raw.get("bound_valid") else 1.0
    candidate = verify(ins, raw["selected"], deadline)
    cuts = raw.get("extra_cut_statistics", {})
    counts = raw.get("operator_statistics", {})
    detail = dict(
        seconds=raw["elapsed_seconds"],
        solver_status=raw.get("solver_status"),
        lower_bound=candidate["objective"] if candidate else 0.0,
        upper_bound=upper,
        verified=candidate is not None,
        scenario_cuts=counts.get("lazy_cuts", 0),
        root_cuts=counts.get("root_cuts", 0),
        capacity_cuts=cuts.get("capacity_cuts_added", 0),
        joint_cuts=cuts.get("joint_cuts_added", 0),
    )
    if cuts.get("optional_failures"):
        detail["cut_errors"] = cuts["optional_failures"]
    return candidate, upper, detail
