import csv
import json
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"


@dataclass(frozen=True)
class Case:
    case_id: str
    N: int
    M: int
    T: int
    K: int
    route: str
    threads: int
    slot_seconds: int

    def inputs(self, panels):
        Q, R, levels = panels
        return Q[: self.K], R[self.T, : self.N, : self.K], levels, self.M

    def options(self):
        return dict(
            name=self.case_id,
            route=self.route,
            threads=self.threads,
            slot_seconds=self.slot_seconds,
        )


def read_cases(folder=DATA):
    cases = []
    grid = set(product((30, 50), range(2, 6), range(10), range(5, 32)))
    with (folder / "settings.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            n, m, t, k = (int(row[c]) for c in ("N", "M", "T", "K"))
            name = f"N{n}_M{m}_T{t}_Kactual{k}"
            if row["case_id"] != name or (n, m, t, k) not in grid:
                raise ValueError(f"Unexpected case {row['case_id']}")
            grid.remove((n, m, t, k))
            cases.append(
                Case(
                    name, n, m, t, k, row["route"], int(row["threads"]), int(row["slot_seconds"])
                )
            )
    if grid:
        raise ValueError(f"Missing settings for {len(grid)} cases")
    return cases


def read_panels(folder=DATA):
    data = json.loads((folder / "panels.json").read_text(encoding="utf-8"))
    Q = np.asarray(data["Q"], dtype=float)
    R = np.asarray(data["R"], dtype=float)
    levels = tuple(data["levels"])
    if Q.shape != (31, 31) or R.shape != (10, 50, 31) or levels != (5, 8, 9, 9):
        raise ValueError("Check the dimensions in panels.json")
    return Q, R, levels
