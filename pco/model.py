from __future__ import annotations

import hashlib
import json
import math
import time
import warnings
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.linalg import null_space
from scipy.optimize import OptimizeWarning, linprog

MODEL_SPEC = "robust-soc-v1;outside=0;distinct-products;ties=buy;K=actual-Q-rows"
TRUSTED_BOUND_STATUSES = {2, 7, 8, 9, 10, 11, 15, 16, 17}


@dataclass
class Instance:
    name: str
    levels: tuple[int, ...]
    M: int
    Q: np.ndarray
    R: np.ndarray
    response: str = "mpc"
    provenance: dict | None = None

    def __post_init__(self):
        self.Q = np.asarray(self.Q, dtype=float)
        self.R = np.asarray(self.R, dtype=float)
        if self.response not in {"mpc", "cbc"}:
            raise ValueError("response must be mpc (equalities) or cbc (inequalities)")
        if self.Q.ndim != 2 or self.R.ndim != 2 or self.R.shape[1] != len(self.Q):
            raise ValueError("Q must be K x L; R must be N x K")
        if (
            self.Q.shape[1] != sum(self.levels)
            or not np.isfinite(self.Q).all()
            or not np.isfinite(self.R).all()
        ):
            raise ValueError("Invalid levels or nonfinite input")
        if min(self.levels) < 1 or not 1 <= self.M <= math.prod(self.levels) or self.N < 1:
            raise ValueError("Invalid product/customer counts")
        self.attributes = [
            list(range(sum(self.levels[:a]), sum(self.levels[: a + 1])))
            for a in range(len(self.levels))
        ]
        self.picks = list(product(*self.attributes))
        self.S = np.zeros((len(self.picks), self.L))
        for j, p in enumerate(self.picks):
            self.S[j, list(p)] = 1
        self.H = null_space(self.Q)
        self.u0 = np.linalg.lstsq(self.Q, self.R.T, rcond=None)[0].T
        self.eq_residual = float(np.max(np.abs(self.u0 @ self.Q.T - self.R)))
        if self.response == "mpc" and self.eq_residual > 1e-7:
            raise ValueError("Empty/inconsistent equality preference set")
        if self.response == "cbc":
            for n in range(self.N):
                f = linprog(
                    np.zeros(self.L),
                    A_ub=-self.Q,
                    b_ub=-self.R[n],
                    bounds=[(None, None)] * self.L,
                    method="highs",
                )
                if not f.success:
                    raise ValueError("Preference-set nonemptiness could not be established")

    @property
    def N(self):
        return len(self.R)

    @property
    def K(self):
        return len(self.Q)

    @property
    def L(self):
        return sum(self.levels)

    @property
    def J(self):
        return math.prod(self.levels)

    def digest(self):
        h = hashlib.sha256(json.dumps([self.levels, self.M, self.response, MODEL_SPEC]).encode())
        h.update(self.Q.astype("<f8").tobytes())
        h.update(self.R.astype("<f8").tobytes())
        return h.hexdigest()

    def info(self):
        return {
            "name": self.name,
            "N": self.N,
            "M": self.M,
            "K_actual": self.K,
            "levels": self.levels,
            "L": self.L,
            "J": self.J,
            "Q_rank": self.L - self.H.shape[1],
            "nullity": self.H.shape[1],
            "response": self.response,
            "sha256": self.digest(),
            "equality_residual": self.eq_residual,
            "source": self.provenance or {},
        }


def _highs(c, **kwargs):
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"Unrecognized options detected: .*'threads': 1\}",
            category=OptimizeWarning,
        )
        return linprog(c, **kwargs)


def evaluate_customer(ins: Instance, selected, n, tol=1e-7, time_limit=30.0):
    deadline = time.perf_counter() + max(0.0, time_limit)
    selected = tuple(int(j) for j in selected)
    if (
        len(selected) != ins.M
        or len(set(selected)) != ins.M
        or any(j < 0 or j >= ins.J for j in selected)
    ):
        raise ValueError("A portfolio must contain exactly M distinct valid products")
    if not np.isfinite(tol) or tol < 0:
        raise ValueError("tol must be finite and nonnegative")
    feasibility_tol = min(1e-8, tol) if tol > 0 else 1e-10
    metadata = {
        "purchase_threshold": 0.0,
        "boundary_tolerance": tol,
        "feasibility_tolerance": feasibility_tol,
        "evaluation": "residuals",
    }

    def response(status, guaranteed=None, worst=None, witness=None, **extra):
        return {
            "status": status,
            "guaranteed": guaranteed,
            "worst_utility": worst,
            "witness": witness,
            **metadata,
            **extra,
        }

    def metrics(utility, epigraph=None):
        utility = np.asarray(utility, dtype=float)
        if utility.shape != (ins.L,) or not np.isfinite(utility).all():
            return None
        qr = ins.Q @ utility - ins.R[n]
        preference_violation = (
            float(np.max(np.abs(qr))) if ins.response == "mpc" else float(max(0.0, -np.min(qr)))
        )
        selected_max = float(np.max(ins.S[list(selected)] @ utility))
        values = {
            "preference_violation": preference_violation,
            "selected_max_utility": selected_max,
        }
        if epigraph is not None:
            values["epigraph_violation"] = max(0.0, selected_max - epigraph)
        return values

    remaining = deadline - time.perf_counter()
    if remaining <= 0:
        return response("oracle_wall_budget")
    c = np.r_[np.zeros(ins.L), 1.0]
    aub = np.column_stack([ins.S[list(selected)], -np.ones(ins.M)])
    bub = np.zeros(ins.M)
    kwargs = dict(
        bounds=[(None, None)] * (ins.L + 1),
        method="highs",
        options={
            "threads": 1,
            "time_limit": remaining,
            "primal_feasibility_tolerance": 1e-9,
            "dual_feasibility_tolerance": 1e-9,
        },
    )
    if ins.response == "mpc":
        kwargs.update(A_eq=np.column_stack([ins.Q, np.zeros(ins.K)]), b_eq=ins.R[n])
    else:
        aub = np.vstack([aub, np.column_stack([-ins.Q, np.zeros(ins.K)])])
        bub = np.r_[bub, -ins.R[n]]
    r = _highs(c, A_ub=aub, b_ub=bub, **kwargs)
    if r.status == 0:
        if r.x is None or not np.isfinite(r.fun) or not np.isfinite(r.x).all():
            return response("oracle_nonfinite_solution")
        value = float(r.fun)
        residuals = metrics(r.x[: ins.L], float(r.x[-1]))
        if (
            residuals is None
            or residuals["preference_violation"] > feasibility_tol
            or residuals["epigraph_violation"] > feasibility_tol
            or abs(float(r.x[-1]) - value) > feasibility_tol
        ):
            return response("oracle_primal_residual_failed", worst=value, residuals=residuals)

        identified_value = None
        if ins.response == "mpc" and not ins.H.shape[1]:
            identified_value = float(np.max(ins.S[list(selected)] @ ins.u0[n]))
            if abs(identified_value - value) > feasibility_tol:
                return response(
                    "identified_value_disagrees",
                    worst=value,
                    residuals=residuals,
                    identified_worst_utility=identified_value,
                )
        boundary = value != 0.0 and abs(value) <= tol
        boundary = boundary or (
            identified_value is not None
            and identified_value != 0.0
            and abs(identified_value) <= tol
        )
        if boundary:
            return response(
                "numerical_boundary_uncertain",
                worst=value,
                residuals=residuals,
                identified_worst_utility=identified_value,
            )
        if value < 0:
            if residuals["selected_max_utility"] >= -tol:
                return response(
                    "numerical_witness_margin_uncertain", worst=value, residuals=residuals
                )
            return response(
                "optimal",
                False,
                value,
                r.x[: ins.L].tolist(),
                witness_validated=True,
                residuals=residuals,
            )
        return response(
            "optimal", True, value, residuals=residuals, numerical_zero_tie=value == 0.0
        )
    if r.status == 3:
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            return response("unbounded_witness_budget_exhausted", False, unbounded_proven=True)
        kw = dict(
            bounds=[(None, None)] * ins.L,
            method="highs",
            options={
                "threads": 1,
                "time_limit": remaining,
                "primal_feasibility_tolerance": 1e-9,
                "dual_feasibility_tolerance": 1e-9,
            },
        )
        aa, bb = ins.S[list(selected)], -np.ones(ins.M)
        if ins.response == "mpc":
            kw.update(A_eq=ins.Q, b_eq=ins.R[n])
        else:
            aa, bb = np.vstack([aa, -ins.Q]), np.r_[bb, -ins.R[n]]
        w = _highs(np.zeros(ins.L), A_ub=aa, b_ub=bb, **kw)
        if not w.success:
            return response(
                "unbounded_witness_unresolved",
                False,
                unbounded_proven=True,
                witness_solver_status=int(w.status),
            )
        residuals = metrics(w.x)
        if (
            residuals is None
            or residuals["preference_violation"] > feasibility_tol
            or residuals["selected_max_utility"] > -1.0 + feasibility_tol
        ):
            return response(
                "unbounded_witness_residual_failed",
                residuals=residuals,
                unbounded_solver_status=True,
                witness_validated=False,
            )
        return response(
            "unbounded",
            False,
            witness=w.x.tolist(),
            unbounded_proven=True,
            witness_validated=True,
            residuals=residuals,
        )
    return response(f"oracle_status_{r.status}", message=r.message)
