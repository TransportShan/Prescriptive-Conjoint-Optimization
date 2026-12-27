import os

os.environ.setdefault("SOURCE_DATE_EPOCH", "1797552000")
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullLocator
from matplotlib.transforms import Bbox
from summarize import METHODS, ROOT, observations

TITLES = METHODS
FIG = ROOT / "figures"
K, W, G = "#000000", "#ffffff", "#808080"

NAVY, COPPER, TEAL, PLUM = "#174f7c", "#b0501e", "#007766", "#78557f"
METHOD_COLORS = (NAVY, COPPER, TEAL, PLUM)
GAP_SCALE = (W, "#d9eaf3", "#a6cddf", "#6da7c6", "#3b7ba5", "#20537e", "#102e4c")
TIME_SCALE = (W, "#f9e4c5", "#eec18d", "#dc9356", "#bd652e", "#8e401e", "#582516")

installed = {t.name for t in font_manager.fontManager.ttflist}
SERIF = next(
    s
    for s in [
        "Times New Roman",
        "TeX Gyre Termes",
        "Liberation Serif",
        "STIXGeneral",
        "DejaVu Serif",
    ]
    if s in installed
)
WIDTH = 6.46
mpl.rcParams.update(
    {
        "font.family": SERIF,
        "font.size": 9.6,
        "axes.labelsize": 9.7,
        "mathtext.fontset": "stix",
        "axes.titlesize": 10.5,
        "axes.titleweight": "normal",
        "text.color": K,
        "axes.titlecolor": K,
        "axes.labelcolor": K,
        "axes.edgecolor": K,
        "axes.prop_cycle": mpl.cycler(color=[K, G]),
        "axes.facecolor": W,
        "figure.facecolor": W,
        "savefig.facecolor": W,
        "savefig.edgecolor": W,
        "axes.linewidth": 0.53,
        "xtick.labelsize": 8.95,
        "ytick.labelsize": 8.95,
        "xtick.color": K,
        "ytick.color": K,
        "xtick.major.size": 2.7,
        "ytick.major.size": 2.7,
        "xtick.major.width": 0.48,
        "ytick.major.width": 0.48,
        "xtick.major.pad": 3.1,
        "ytick.major.pad": 3.1,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "legend.frameon": False,
        "legend.handlelength": 2.65,
        "legend.handletextpad": 0.55,
        "legend.columnspacing": 1.5,
        "legend.fontsize": 9.4,
        "lines.solid_capstyle": "butt",
        "lines.dash_capstyle": "butt",
        "lines.solid_joinstyle": "round",
        "lines.dash_joinstyle": "round",
        "lines.scale_dashes": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "PCOgray18",
        "path.simplify": False,
        "hatch.linewidth": 0.4,
        "hatch.color": G,
        "text.usetex": False,
        "svg.image_inline": True,
    }
)
if "text.antialiased" in mpl.rcParams:
    mpl.rcParams["text.antialiased"] = True


def finish(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.canvas.draw()
    height, width = fig.get_figheight(), fig.get_figwidth()
    box = Bbox.from_extents(0, 0, width, height - 18 / 72) if name == "attainment" else None
    fig.savefig(
        FIG / (name + ".pdf"),
        bbox_inches=box,
        pad_inches=0,
        metadata={"Author": "", "Creator": "PCO", "Title": name.replace("_", " ")},
    )
    plt.close(fig)
    print(name + ".pdf")


def series(i, mark=True):
    return dict(
        color=[K, K, K, G][i],
        lw=[1.3, 0.96, 1, 1.25][i],
        ls=["solid", (0, (5.4, 2.5)), (0, (1.4, 1.65)), (0, (6.5, 2, 1.2, 2))][i],
        marker=["o", "s", "^", "D"][i] if mark else None,
        mfc=[K, W, W, W][i],
        mec=K,
        mew=0.76,
        ms=[4.1, 4.1, 4.55, 4.05][i],
    )


def ec_series(i, mark=True):
    c = METHOD_COLORS[i]
    return dict(
        series(i, mark),
        color=c,
        mec=c,
        mfc=c if i == 0 else W,
        lw=[1.36, 1.09, 1.10, 1.14][i],
        mew=0.86,
    )


def common_key(fig, anchor=(0.515, 0.002)):
    fig.legend(
        [Line2D([], [], **ec_series(i)) for i in range(4)],
        TITLES,
        ncol=4,
        loc="lower center",
        bbox_to_anchor=anchor,
        borderaxespad=0,
        borderpad=0.26,
        columnspacing=2.2,
    )


def attainment(x):
    curve = []
    for method, g in x.groupby("method", sort=False):
        for key, nums in [("closed_seconds", g[g.closed].seconds), ("gap_pct", g.gap * 100)]:
            for threshold, count in nums.value_counts().sort_index().cumsum().items():
                curve.append(
                    dict(
                        method=method,
                        criterion=key,
                        threshold=threshold,
                        pct=100 * count / len(g),
                    )
                )
    d = pd.DataFrame(curve)
    fig = plt.figure(figsize=(WIDTH, 2.88))
    a = fig.add_axes([0.064, 0.257, 0.388, 0.613])
    b = fig.add_axes([0.563, 0.257, 0.396, 0.613])
    for ax, key, x0, x1, xticks, lab in [
        (
            a,
            "closed_seconds",
            1.0,
            3600.0,
            [1, 10, 100, 1000, 3600],
            "Return time (seconds, log scale)",
        ),
        (
            b,
            "gap_pct",
            0.001,
            100.0,
            [0.001, 0.01, 0.1, 1, 10, 100],
            "Relative gap target (%, log scale)",
        ),
    ]:
        ax.set_xscale("log")
        ax.set(xlim=(x0, x1), ylim=(0, 102), yticks=range(0, 101, 20), xlabel=lab)
        ax.set_xticks(xticks, [f"{v:,g}" for v in xticks])
        ax.xaxis.set_minor_locator(NullLocator())
        for i, method in enumerate(METHODS):
            s = d[(d.method == method) & (d.criterion == key)].sort_values("threshold")
            t = s.threshold.to_numpy()
            v = s.pct.to_numpy()
            assert len(t) > 0 and np.all(np.diff(v) >= 0) and t[-1] <= x1
            ix = np.searchsorted(t, x0, "right")
            xx = np.r_[x0, t[ix:], x1]
            yy = np.r_[v[ix - 1] if ix else 0, v[ix:], v[-1]]
            line = ec_series(i, False)
            line["lw"] = [1.29, 1.01, 1.02, 1.06][i]
            ax.step(xx, yy, where="post", **line, clip_on=False, zorder=9 - i)

            positions = (
                (
                    [16, 100, 520, 2400],
                    [9, 55, 365, 1350],
                    [25, 155, 875, 2960],
                    [13, 89, 640, 2190],
                )
                if ax is a
                else (
                    [0.004, 0.14, 2, 20],
                    [0.0025, 0.065, 0.85, 12],
                    [0.007, 0.23, 3.5, 32],
                    [0.012, 0.53, 5.4, 51],
                )
            )
            step = np.asarray(positions[i])
            k = np.searchsorted(xx, step, "right") - 1
            keep = (yy[k] > 1.1) & (yy[k] < 99.7)
            ax.plot(
                step[keep], yy[k][keep], **dict(ec_series(i), ls="none", ms=4.02), zorder=15 - i
            )
    common_key(fig)
    finish(fig, "attainment")


def field(ax, codes, palette):
    h, w = codes.shape
    ax.set(xlim=(0, w), ylim=(0, h))
    ground = np.asarray(palette)[codes]
    for row, band in enumerate(ground):
        cuts = np.r_[0, np.where(band[1:] != band[:-1])[0] + 1, w]
        for l, r in zip(cuts, cuts[1:]):
            shade = band[l]
            if shade != W:
                ax.add_patch(
                    Rectangle(
                        (l, row),
                        r - l,
                        1,
                        facecolor=shade,
                        ec=shade,
                        lw=0.055,
                        antialiased=False,
                        zorder=1,
                    )
                )
    for side in ax.spines.values():
        side.set_visible(True)
        side.set_linewidth(0.45)
        side.set_color("#48545d")
        side.set_zorder(9)


def mapping(x, metric, n):
    gap = metric == "gap"
    codes = []
    for method in METHODS:
        for m in (2, 3, 4, 5):
            a = x[(x.N == n) & (x.M == m) & (x.method == method)]

            def matrix(col):
                frame = (
                    a.pivot(index="K", columns="T", values=col).sort_index().sort_index(axis=1)
                )
                assert frame.index.tolist() == list(range(5, 32))
                assert frame.columns.tolist() == list(range(10))
                return frame.to_numpy()

            if gap:
                classes = np.where(
                    matrix("closed"),
                    0,
                    1 + np.searchsorted([1, 5, 10, 25, 50], 100 * matrix("gap"), side="left"),
                )
            else:
                classes = np.searchsorted(
                    [10, 60, 300, 900, 1800, 3500], matrix("seconds"), side="left"
                )
            assert np.all((classes >= 0) & (classes <= 6))
            codes.append(classes)
    assert len(codes) == 16 and sum(q.size for q in codes) == 4320
    return codes


def maps(x, metric, n):
    gap = metric == "gap"
    palette = GAP_SCALE if gap else TIME_SCALE
    codes = mapping(x, metric, n)
    fig, axes = plt.subplots(4, 4, figsize=(WIDTH, 7.03))
    fig.subplots_adjust(
        left=0.117, right=0.983, bottom=0.12, top=0.914, wspace=0.10, hspace=0.126
    )
    ticks = np.array([5, 10, 15, 20, 25, 31])
    for idx, ax in enumerate(axes.flat):
        i, j = divmod(idx, 4)
        classes = codes[idx]
        field(ax, classes, palette)
        if not classes.any():
            ax.text(
                0.5,
                0.5,
                "All 270 closed" if gap else "All 270 within 10 s",
                ha="center",
                va="center",
                transform=ax.transAxes,
                fontsize=9.15,
                fontstyle="italic",
                color="#384754",
            )
        ax.set_xticks(np.arange(10) + 0.5, [str(j) for j in range(10)])
        ax.set_yticks(ticks - 4.5, [str(q) for q in ticks])
        ax.tick_params(axis="both", labelsize=7.9, length=1.9, pad=2.5, width=0.45)
        ax.tick_params(axis="x", top=i == 0, labeltop=i == 0, bottom=False, labelbottom=False)
        ax.tick_params(axis="y", left=j == 0, labelleft=j == 0, right=False, labelright=False)
        if i == 0:
            fig.text(
                ax.get_position().x0 + 0.5 * ax.get_position().width,
                0.989,
                "$M=" + str(j + 2) + "$",
                ha="center",
                va="top",
                fontsize=10.9,
            )
        if j == 0:
            fig.text(
                0.027,
                ax.get_position().y0 + 0.5 * ax.get_position().height,
                TITLES[i],
                va="center",
                ha="center",
                rotation=90,
                fontsize=10.1,
            )
    fig.text(0.062, 0.939, "$K$ / $T$", fontsize=10.2, ha="center", va="center")
    labels = (
        ["Closed", "≤1", "1–5", "5–10", "10–25", "25–50", ">50"]
        if gap
        else ["≤10", "10–60", "60–300", "300–900", "900–1,800", "1,800–3,500", ">3,500"]
    )
    key = fig.add_axes([0.092, 0.07, 0.89, 0.0194])
    field(key, np.arange(7)[None, :], palette)
    key.set_xticks(np.arange(7) + 0.5, labels)
    key.set_yticks([])
    key.tick_params(axis="x", labelsize=8.65, length=0, pad=3.5)
    for xi in range(1, 7):
        key.axvline(xi, color=W if xi > 1 else "#83939c", lw=0.46)
    fig.text(0.092, 0.010, "Relative gap (%)" if gap else "Return time (seconds)", fontsize=9.55)
    finish(fig, f"{metric}_N{n}")


if __name__ == "__main__":
    results = observations()
    attainment(results)
    for n in (30, 50):
        for metric in ("gap", "time"):
            maps(results, metric, n)
