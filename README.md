# Prescriptive Conjoint Optimization

A firm offers the same product line to every customer. A sale is guaranteed if, for every partworth vector consistent with the customer's responses, the customer accepts at least one product. The guaranteed share of choice (SOC) is the fraction of customers who meet this condition. A tie with the outside option counts as a purchase.

The [solver](pco) implements the proposed method for a fixed questionnaire with common survey equations. The [recorded results](data/results.csv) cover the proposed method, MILP, BM2019, and AJR2026 on the same 2160 instances.

[Technical notes](Technical_Notes.pdf) · [Overall results](tables/overall.csv) · [Results by line size](tables/by_M.csv) · [Figures](figures)

## Solve a survey instance

Run these commands from the directory containing this file with Python 3.10 or later.

```sh
python -m pip install -r requirements.txt
python -m pco --case N30_M2_T0_Kactual5
```

This example searches the catalog for a pair of products. The best pair guarantees 8 purchases among 30 customers. Its lower and upper bounds coincide.

Runs with three or more products use the Gurobi Python interface and require a license for the full model size. The following command solves a four-product instance with a 600-second limit on the slot model and a 3600-second limit on the run.

```sh
python -m pco --n 30 --m 4 --t 0 --k 7
```

Each invocation creates a directory under `runs/` and saves one JSON file per instance. The file records the selected product IDs, customer purchase indicators, bounds, gap, elapsed seconds, and stage statistics. Use `--out PATH` to set the parent directory.

`python -m pco --n 30 --m 3 --list` lists the 270 matching cases with their settings. Omit `--list` to solve them in sequence. `python -m pco --all` runs all 2160 cases. Set `--time-limit`, `--slot-seconds`, or `--threads` to change the budget per case, the hybrid initialization limit, or the Gurobi thread count.

## Survey data and solution method

Each case is identified by the customer count `N` (30 or 50), line size `M` (2 through 5), survey panel `T` (0 through 9), and equation count `K` (5 through 31). The solver reads two files.

- [panels.json](data/panels.json) contains the attribute level counts, the 31 by 31 question matrix `Q`, and the response array `R` for 10 panels of 50 customers. The instance uses `Q[:K]` and `R[T, :N, :K]`. The first four rows fix the baseline partworths. Each subsequent row compares two products. The number of unidentified directions is 31 − K.
- [settings.csv](data/settings.csv) gives the route, Gurobi thread count, and time allowed for the initial slot model in seconds. A zero slot limit indicates a direct start. The solver seed is zero.

All four line sizes use the same responses for a given panel. The first 30 customers form the smaller sample. The four attributes have 5, 8, 9, and 9 levels, giving 3240 products. Product IDs and level indices start at zero. The product with levels `(a, b, c, d)` has ID `((a * 8 + b) * 9 + c) * 9 + d`.

| Route | Computation |
| --- | --- |
| `pairs` | [Group projections](pco/pairs.py) by lines through the origin and evaluate the relevant pairs. |
| `lbbd` | [Solve the catalog master](pco/catalog.py) by logic-based Benders decomposition. A feasible partworth vector under which a customer rejects the line gives a scenario inequality. |
| `hybrid` | Start with the [activated slot MILP](pco/slots.py). If the gap remains open and time permits, pass the verified line and available upper bound to the catalog master. |

The hybrid search separates [capacity inequalities](pco/capacity_cuts.py) and [joint inequalities](pco/joint_cuts.py) when applicable. The [line evaluator](pco/validation.py) checks each chosen line against the survey equations in rational arithmetic. Sections S.1–S.3 of the [notes](Technical_Notes.pdf) give the derivations. Sections S.4 and S.5 study a new survey response and a reduction in the number of common directions.

To supply a questionnaire in Python, call `pco.solve` with a route from the table. Use an integer question matrix with one column per attribute level and a response matrix with one row per customer. This example uses two products whose utility sum is fixed by the first equation.

```python
from pco import solve

Q = [[1, 1, 0], [0, 0, 1]]
R = [[0, -1], [2, -1], [-1, -1]]
result = solve(Q, R, (3,), 2, route="pairs")
print(result["selected"], result["buyers"])
```

Products 0 and 1 together guarantee purchases by the first two customers. The third can assign both products negative utility.

## Reproduce the reported comparisons

The three scripts read the archived survey data and run records. They run independently of Gurobi.

```sh
python scripts/summarize.py
python scripts/verify_lines.py
python scripts/draw_figures.py
```

The first command rebuilds the 11 CSV files in [tables](tables), including [Table 2](tables/overall.csv) and [Table EC.2](tables/stages.csv). The second checks all 8640 selected lines, covering 345600 customer decisions, or 86400 per method. It also evaluates the product combinations in Figure 2 of the article. The checks use the exact rational values of the stored floating-point responses. The third regenerates the five vector PDFs in [figures](figures), using Times New Roman when available and a serif substitute otherwise.

Each row of [results.csv](data/results.csv) gives one method's result on one instance. The columns `product_1` through `product_5` hold the selected IDs, with unused positions left blank. The lower bound L equals `buyers` divided by N. The upper bound U applies to the optimal share for the full catalog.

- The relative `gap` is max(0, U − L) / U when U is positive and zero when both bounds are zero. If L is zero and U is positive, the gap is one.
- The indicator `closed` uses an absolute tolerance of 0.0000002 on U − L. A closed instance can have a small positive relative gap.
- The `seconds` column covers the selected run, including initialization and verification. Each run had a 3600-second budget. For each method and instance we selected the smallest final gap, breaking ties by elapsed time and then by run ID. The same run supplied the line, both bounds, and time. Queueing and other attempts fall outside that interval.

Machines, solver interfaces, thread counts, and concurrent workloads varied across batches. [Thread counts](tables/threads.csv) and Section S.6 give the computing conditions. For a new run the timer starts at the call to `solve` and includes model construction, search, and verification.

[stages.csv](data/stages.csv) covers the 1080 four- and five-product instances. Of the 286 runs that reached the second stage, 274 have detailed cut logs. A blank cut count denotes a missing log. Zero means that the solver added no cut of that type. A run can use both families.

In the summary tables, `_pct` denotes percent, `_pp` percentage points, and `_s` seconds. Columns `within60` and `within600` count closed runs completed by those times. Columns `at1` and `at5` count final gaps at most 1% and 5%. The [paired comparisons](tables/paired.csv) subtract the benchmark lower bound from the proposed lower bound. For upper bounds and gaps they reverse the order, so positive differences favor the proposed method. Sections S.7 and S.8 give the comparisons and purchase checks. Section S.9 covers the pilot studies, and Section S.10 plots the individual cases.

## Tests and typesetting

The [tests](tests) check the survey grid, purchase decisions, bounds, and transfer of the initial line to the master. For the small examples in Sections S.2 and S.3, they test the inequalities on every feasible line.

```sh
python -m unittest discover -s tests
```

Build the [LaTeX source](Technical_Notes.tex) with pdfLaTeX and BibTeX.

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error Technical_Notes.tex
```
