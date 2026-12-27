import time
from fractions import Fraction as F


def exact_support(ins, geometry, n, numerical=None, deadline=None):
    def check():
        if deadline is not None and time.perf_counter() >= deadline:
            raise TimeoutError("exact scenario repair budget")

    check()
    data = geometry.data
    u = list(data.particular_utilities[n])
    if numerical is not None:
        theta = [F(float(numerical[f])) for f in data.free_columns]
        for k, h in enumerate(data.utility_basis):
            for l, hl in enumerate(h):
                if hl:
                    u[l] += hl * theta[k]
    for k, row in enumerate(ins.Q):
        check()
        if sum((F(int(a)) * b for a, b in zip(row, u)), F(0)) != F(float(ins.R[n, k])):
            raise ValueError("repaired witness violates exact original equations")
    good = []
    for j, picks in enumerate(ins.picks):
        if j % 128 == 0:
            check()
        if sum((u[l] for l in picks), F(0)) >= 0:
            good.append(j)
    check()
    return good, dict(
        kind="exact_utility",
        customer=n,
        utility=[str(v) for v in u],
        instance_sha256=ins.digest(),
        full_catalog=True,
    )
