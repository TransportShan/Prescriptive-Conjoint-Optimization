from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TABLES = ROOT / "tables"
TOL = 2e-7
METHODS = ["Proposed", "MILP", "BM2019", "AJR2026"]
if not __debug__:
    raise RuntimeError("Run Python with assertions enabled.")


def write_table(name, frame):
    TABLES.mkdir(exist_ok=True)
    pd.DataFrame(frame).to_csv(TABLES / (name + ".csv"), index=False, lineterminator="\n")


def observations():
    x = pd.read_csv(DATA / "results.csv", float_precision="round_trip")
    keys = ["method", "N", "M", "T", "K"]
    expected = set(product(METHODS, [30, 50], range(2, 6), range(10), range(5, 32)))
    assert len(x) == 8640
    assert set(x[keys].itertuples(index=False, name=None)) == expected
    assert x.groupby("case_id").size().eq(4).all()
    assert x.groupby(["method", "case_id"]).size().eq(1).all()
    assert x.groupby(["N", "M", "T", "K"]).case_id.nunique().eq(1).all()
    assert x.seconds.between(0, 3600, inclusive="right").all()
    assert x.lower_bound.min() >= 0 and x.upper_bound.max() <= 1 + 1e-12
    assert np.allclose(x.buyers / x.N, x.lower_bound, atol=TOL, rtol=0)
    assert (x.lower_bound <= x.upper_bound + TOL).all()
    raw = x.upper_bound - x.lower_bound
    x["width"] = raw.clip(lower=0)
    assert ((x.upper_bound > 0) | (x.lower_bound == 0)).all()
    gaps = x.width / x.upper_bound.where(x.upper_bound > 0, 1)
    assert np.allclose(x.gap, gaps, atol=1e-13, rtol=1e-13)
    assert x.closed.eq((raw <= TOL).astype(int)).all()
    x["gap"] = gaps
    x["closed"] = raw <= TOL
    return x


def measures(a):
    return dict(
        n=len(a),
        closed=int(a.closed.sum()),
        closed_pct=100 * a.closed.mean(),
        at1=(a.gap <= 0.01).sum(),
        at5=(a.gap <= 0.05).sum(),
        gap_pct=100 * a.gap.mean(),
        gap_p90_pct=100 * a.gap.quantile(0.9),
        gap_max_pct=100 * a.gap.max(),
        lb_pct=100 * a.lower_bound.mean(),
        ub_pct=100 * a.upper_bound.mean(),
        width_pp=100 * a.width.mean(),
        mean_s=a.seconds.mean(),
        median_s=a.seconds.median(),
        p90_s=a.seconds.quantile(0.9),
        max_s=a.seconds.max(),
        within60=(a.closed & (a.seconds <= 60)).sum(),
        within600=(a.closed & (a.seconds <= 600)).sum(),
        near_cap=(a.seconds >= 3500).sum(),
        zero_lb_pos_ub=((a.lower_bound == 0) & (a.upper_bound > 0)).sum(),
    )


def summary(x, keys):
    records = []
    for idx, a in x.groupby(keys, sort=False):
        if not isinstance(idx, tuple):
            idx = (idx,)
        records.append({**dict(zip(keys, idx)), **measures(a)})
    return pd.DataFrame(records)


def pairwise(x):
    rel, size = [], []
    for segment, frame in [("all", x), ("M2-3", x[x.M <= 3]), ("M4-5", x[x.M >= 4])]:
        ref = frame[frame.method == METHODS[0]].set_index("case_id")
        for method in METHODS[1:]:
            a = frame[frame.method == method].set_index("case_id").loc[ref.index]
            dl = ref.lower_bound - a.lower_bound
            du = a.upper_bound - ref.upper_bound
            dg = a.gap - ref.gap
            rel.append(
                dict(
                    sample=segment,
                    method=method,
                    n=len(a),
                    better_lb=(dl > TOL).sum(),
                    equal_lb=(dl.abs() <= TOL).sum(),
                    worse_lb=(dl < -TOL).sum(),
                    lb_pp=100 * dl.mean(),
                    upper_pp=100 * du.mean(),
                    width_pp=100 * (a.width - ref.width).mean(),
                    gap_pp=100 * dg.mean(),
                    gap_win=(dg > TOL).sum(),
                    gap_tie=(dg.abs() <= TOL).sum(),
                    gap_loss=(dg < -TOL).sum(),
                    proposed_faster=(a.seconds > ref.seconds).sum(),
                )
            )
    for method in METHODS:
        a = x[x.method == method].set_index(["N", "T", "K"])
        for m in (2, 3, 4):
            left, right = a[a.M == m].align(a[a.M == m + 1], axis=0, join="inner")
            assert len(left) == 540
            dg = left.gap - right.gap
            dt = left.seconds - right.seconds
            size.append(
                dict(
                    method=method,
                    from_M=m,
                    to_M=m + 1,
                    n=len(left),
                    gap_reduction_pp=100 * dg.mean(),
                    gap_improves=(dg > TOL).sum(),
                    gap_tied=(dg.abs() <= TOL).sum(),
                    gap_worsens=(dg < -TOL).sum(),
                    time_reduction_s=dt.mean(),
                    faster=(dt > 0).sum(),
                    both_improve=((dg > TOL) & (dt > 0)).sum(),
                )
            )
    write_table("paired", rel)
    write_table("within_method_changes", size)


def stages(x):
    s = pd.read_csv(DATA / "stages.csv")
    r = x[(x.method == "Proposed") & (x.M >= 4)]
    a = r.merge(s, on=["case_id", "M"], validate="one_to_one")
    assert len(a) == len(s) == 1080
    assert (a.first_stage_closed + a.entered_lbbd).eq(1).all()
    assert (a.first_stage_closed + a.lbbd_closed).eq(a.closed).all()
    assert (a.detailed_cut_log <= a.entered_lbbd).all()
    for c in ["joint_cuts", "capacity_cuts"]:
        assert a[c].notna().eq(a.detailed_cut_log == 1).all()
    groups = []
    for m, g in a.groupby("M"):
        groups.append(
            dict(
                M=m,
                cases=len(g),
                first_closed=g.first_stage_closed.sum(),
                entered=g.entered_lbbd.sum(),
                second_closed=g.lbbd_closed.sum(),
                open_cases=(~g.closed).sum(),
                logs=g.detailed_cut_log.sum(),
                capacity_runs=(g.capacity_cuts > 0).sum(),
                joint_runs=(g.joint_cuts > 0).sum(),
                capacity_cuts=int(g.capacity_cuts.sum()),
                joint_cuts=int(g.joint_cuts.sum()),
            )
        )
    assert sum(t["first_closed"] for t in groups) == 794
    assert sum(t["second_closed"] for t in groups) == 115
    assert sum(t["logs"] for t in groups) == 274
    assert sum(t["joint_runs"] for t in groups) == 105
    write_table("stages", groups)


def main():
    x = observations()
    overall = summary(x, ["method"])
    assert list(overall.closed) == [1987, 772, 1202, 848]
    assert list(overall.within600) == [1777, 589, 754, 661]
    assert list(overall.gap_pct.round(3)) == [0.323, 10.822, 6.054, 36.738]
    write_table("overall", overall)
    for label, fields in [("by_M", ["M"]), ("by_NM", ["N", "M"]), ("by_K", ["K"])]:
        write_table(label, summary(x, ["method"] + fields))
    write_table("large_lines", summary(x[x.M >= 4], ["method"]))
    write_table("by_survey", summary(x[(x.M >= 4) & (x.method == "Proposed")], ["N", "K"]))
    write_table(
        "threads", x.groupby(["method", "M", "threads"]).size().reset_index(name="records")
    )
    evidence = []
    for method, r in x.groupby("method", sort=False):
        full = r.buyers.eq(r.N)
        pairs = r.M.eq(2) & ~full & (method == "Proposed")
        assert r.closed[full | pairs].all()
        evidence.append(
            dict(
                method=method,
                coverage_one=full.sum(),
                pairs=pairs.sum(),
                other_closed=(r.closed & ~full & ~pairs).sum(),
                open_count=(~r.closed).sum(),
            )
        )
    write_table("evidence", evidence)
    stages(x)
    pairwise(x)
    print(
        overall[
            ["method", "n", "closed", "within600", "gap_pct", "mean_s", "median_s"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
