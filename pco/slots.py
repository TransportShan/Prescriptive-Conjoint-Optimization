import math
import time

import numpy as np
from gurobipy import GRB, quicksum

from .model import TRUSTED_BOUND_STATUSES
from .validation import LineEvaluator


def build_slots(model, ins):
    M, N, L = ins.M, ins.N, ins.L
    y = model.addVars(N, vtype=GRB.BINARY, name="y")
    model.setObjective(quicksum(y.values()) / N, GRB.MAXIMIZE)
    beta = model.addVars(N, ins.K, lb=-GRB.INFINITY, name="beta")
    u = model.addVars(M, L, vtype=GRB.BINARY, name="u")
    w = model.addVars(N, M, ub=1, name="w")
    gamma = model.addVars(N, M, L, name="gamma")
    for m in range(M):
        for levels in ins.attributes:
            model.addConstr(quicksum(u[m, l] for l in levels) == 1)
    for n in range(N):
        model.addConstr(quicksum(w[n, m] for m in range(M)) == y[n])
        for m in range(M):
            for l in range(L):
                model.addConstr(gamma[n, m, l] <= u[m, l])
            for levels in ins.attributes:
                model.addConstr(quicksum(gamma[n, m, l] for l in levels) == w[n, m])

    radix = np.cumprod([1, *ins.levels[:-1]])
    codes = [
        quicksum(
            int(radix[a]) * k * u[m, l]
            for a, levels in enumerate(ins.attributes)
            for k, l in enumerate(levels)
        )
        for m in range(M)
    ]
    for m in range(M - 1):
        model.addConstr(codes[m] + 1 <= codes[m + 1])

    for n in range(N):
        model.addConstr(quicksum(float(ins.R[n, k]) * beta[n, k] for k in range(ins.K)) >= 0)
        for l in range(L):
            dual = quicksum(float(ins.Q[k, l]) * beta[n, k] for k in np.flatnonzero(ins.Q[:, l]))
            model.addConstr(dual == quicksum(gamma[n, m, l] for m in range(M)))
    model.update()
    return u


def initialize(ins, environment, seconds, threads, seed):
    import gurobipy as gp

    started = time.perf_counter()
    deadline = started + seconds
    stop = deadline - min(15.0, max(1.0, seconds * 0.1))

    def interrupt(model, where):
        if time.perf_counter() >= stop:
            model.terminate()

    result = dict(upper_bound=None, selected=None, validation=None, status=None)
    with gp.Model("activated_slots", env=environment) as model:
        params = dict(
            OutputFlag=0,
            Threads=threads,
            Seed=seed,
            MIPGap=0.0,
            MIPGapAbs=0.0,
            FeasibilityTol=1e-8,
            IntFeasTol=1e-8,
            OptimalityTol=1e-8,
            Presolve=2,
            MIPFocus=1,
            Cuts=2,
        )
        for key, value in params.items():
            model.setParam(key, value)
        u = build_slots(model, ins)
        products = {p: j for j, p in enumerate(ins.picks)}
        remaining = stop - time.perf_counter()
        if remaining > 0:
            model.Params.TimeLimit = remaining
            model.optimize(interrupt)
            result["status"] = model.Status
            if model.Status in TRUSTED_BOUND_STATUSES and time.perf_counter() <= deadline:
                bound = float(model.ObjBound)
                if math.isfinite(bound) and bound >= -1e-7:
                    result["upper_bound"] = min(1.0, max(0.0, bound) + 1e-7)
            if model.SolCount and time.perf_counter() <= deadline:
                line = [
                    products[
                        tuple(max(levels, key=lambda l: u[m, l].X) for levels in ins.attributes)
                    ]
                    for m in range(ins.M)
                ]
                try:
                    check = LineEvaluator(ins, deadline).evaluate(line)
                except TimeoutError:
                    check = None
                if check and check["complete"] and time.perf_counter() <= deadline:
                    result.update(selected=line, validation=check)
    result["seconds"] = time.perf_counter() - started
    return result
