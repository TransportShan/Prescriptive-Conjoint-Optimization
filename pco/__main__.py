import argparse
import datetime
import json
import math
import sys
import tempfile
from pathlib import Path

from .api import solve
from .benchmark import read_cases, read_panels


def positive_number(text):
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("Enter a positive number of seconds")
    return value


def main():
    parser = argparse.ArgumentParser(
        prog="python -m pco",
        description="Solve product line design instances from the survey panels.",
    )
    parser.add_argument("--case", help="Case ID from data/settings.csv")
    parser.add_argument("--n", type=int, choices=(30, 50), help="Number of customers")
    parser.add_argument("--m", type=int, choices=range(2, 6), help="Products in the line")
    parser.add_argument("--t", type=int, choices=range(10), help="Survey panel")
    parser.add_argument("--k", type=int, metavar="K", help="Number of equations, 5 through 31")
    parser.add_argument("--all", action="store_true", help="Run all 2160 cases")
    parser.add_argument(
        "--list", action="store_true", help="Print the selected cases and settings"
    )
    parser.add_argument(
        "--time-limit",
        type=positive_number,
        default=3600,
        metavar="SECONDS",
        help="Time per case, including verification (default 3600)",
    )
    parser.add_argument(
        "--slot-seconds",
        type=positive_number,
        metavar="SECONDS",
        help="Change the first-stage limit for hybrid cases",
    )
    parser.add_argument(
        "--threads", type=int, choices=range(1, 7), help="Gurobi threads per model"
    )
    parser.add_argument(
        "--out", type=Path, default=Path("runs"), help="Parent folder for new runs"
    )
    args = parser.parse_args()
    criteria = dict(case_id=args.case, N=args.n, M=args.m, T=args.t, K=args.k)
    filters = {k: v for k, v in criteria.items() if v is not None}
    if args.all and filters:
        parser.error("Use either --all or case filters")
    if not (args.all or filters or args.list):
        parser.print_help()
        return 0
    cases = [c for c in read_cases() if all(getattr(c, k) == v for k, v in filters.items())]
    if not cases:
        parser.error("No case matches these filters")
    if args.slot_seconds and not any(c.route == "hybrid" for c in cases):
        parser.error("Select a hybrid case to change the slot limit")
    if not args.list:
        panels = read_panels()
        args.out.mkdir(parents=True, exist_ok=True)
        prefix = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_")
        directory = Path(tempfile.mkdtemp(prefix=prefix, dir=args.out))
        print(directory.resolve(), flush=True)
    pending = 0
    for i, case in enumerate(cases, 1):
        options = case.options()
        if args.threads and case.route != "pairs":
            options["threads"] = args.threads
        if case.route == "hybrid" and args.slot_seconds:
            options["slot_seconds"] = args.slot_seconds
        if args.list:
            print(case.case_id, case.route, options["threads"], options["slot_seconds"])
            continue
        print(f"[{i}/{len(cases)}] {case.case_id}  {case.route}", flush=True)
        result = solve(*case.inputs(panels), **options, time_limit=args.time_limit)
        result["T"] = case.T
        path = directory / (case.case_id + ".json")
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if result["selected"] is None:
            pending += 1
        print(
            f"  {result['status']}  buyers={result['buyers']}/{case.N}  "
            f"gap={result['gap']:.6%}  {result['seconds']:.2f} s",
            flush=True,
        )
    return int(pending > 0)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, ImportError, RuntimeError, ArithmeticError) as exc:
        sys.exit(str(exc))
