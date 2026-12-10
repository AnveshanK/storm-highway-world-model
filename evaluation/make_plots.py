'''
Report figures from the four training runs.
usage (from the repository root):  python evaluation/make_plots.py   (reads results/, writes evaluation/figures/)
'''
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# fixed categorical order (colour follows the method, everywhere)
METHODS = [  # key, label, run dir, colour
    ("storm", "STORM (Transformer)", "run1-base", "#257de0"),
    ("dreamer", "DreamerV3", "run4-dreamer", "#f47230"),
    ("gru", "STORM with GRU", "run3-gru", "#00b894"),
    ("ens", "STORM + ensemble", "run2-ens", "#f2a600"),
]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
SHIFT = 50000

plt.rcParams.update({
    "font.size": 13, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
    "figure.dpi": 150, "savefig.bbox": "tight", "figure.facecolor": "#fdfcf9", "axes.facecolor": "#fdfcf9",
})


def binned(x, y, width=2500, end=102000):
    edges = np.arange(0, end + width, width)
    centers, vals = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (x >= a) & (x < b)
        if m.sum() > 0:
            centers.append((a + b) / 2)
            vals.append(np.nanmean(y[m]))
    return np.array(centers), np.array(vals)


def shift_marker(ax, ytext):
    ax.axvline(SHIFT, color="#8a8a8a", lw=1.2, ls="--")
    ax.axvspan(0, SHIFT, color="#f4f7fb", zorder=0)
    ax.text(SHIFT / 2, ytext, "light traffic (10 cars)", ha="center", color=TEXT2, fontsize=11)
    ax.text(SHIFT + 26000, ytext, "dense traffic (50 cars)", ha="center", color=TEXT2, fontsize=11)


def kfmt(ax):
    ax.set_xlim(0, 102000)
    ax.set_xticks(range(0, 100001, 20000))
    ax.set_xticklabels([f"{v//1000}k" for v in range(0, 100001, 20000)])
    ax.set_xlabel("real environment steps")


def label_end(ax, x, y, text, color, label_y=None):
    ax.plot(x[-1], y[-1], "o", color=color, ms=6, mec="white", mew=1.5, zorder=5, clip_on=False)
    ax.annotate(text, (x[-1], y[-1]), xytext=(x[-1] + 2500, y[-1] if label_y is None else label_y),
                textcoords="data", va="center", fontsize=11, color=TEXT, annotation_clip=False)


def learning_curves(res, out):
    eps = {}
    for key, label, d, c in METHODS:
        rows = list(csv.DictReader(open(f"{res}/{d}/episodes.csv")))
        eps[key] = (np.array([int(r["env_step"]) for r in rows]), np.array([float(r["episode_return"]) for r in rows]),
                    np.array([int(r["crashed"]) for r in rows]))
    for metric, idx, ylabel, fname, ylim, ytext in [
            ("return", 1, "average episode return", "learning_return.png", (0, 31), 30),
            ("crash", 2, "episodes ending in a crash (%)", "learning_crash.png", (0, 105), 103)]:
        fig, ax = plt.subplots(figsize=(11, 4.8))
        shift_marker(ax, ytext)
        ends = []
        for key, label, d, c in METHODS:
            x, y = binned(eps[key][0], eps[key][idx] * (100 if metric == "crash" else 1))
            ax.plot(x, y, color=c, lw=2, label=label, solid_capstyle="round")
            ends.append((y[-1], key, label, c, x, y))
        if metric == "crash":
            ends = [e for e in ends if e[1] == "dreamer"]
            ax.annotate("3 STORM variants", (101000, 94), xytext=(103500, 94), va="center", fontsize=11,
                        color=TEXT, annotation_clip=False)
        # direct end labels, nudged apart
        ends.sort(key=lambda e: e[0])
        last = -1e9
        for val, key, label, c, x, y in ends:
            pos = max(val, last + (1.8 if metric == "return" else 6))
            label_end(ax, x, y, label, c, label_y=pos)
            last = pos
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel)
        kfmt(ax)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4, fontsize=11)
        ax.set_title(f"Training curves: {'return' if metric == 'return' else 'crash rate'} (mean over 2.5k-step bins)",
                     loc="left", color=TEXT, fontsize=14)
        fig.savefig(f"{out}/{fname}")
        plt.close(fig)


def prediction_error(res, out):
    fig, ax = plt.subplots(figsize=(11, 4.8))
    shift_marker(ax, 73)
    ends = []
    for key, label, d, c in METHODS:
        if key == "dreamer":
            continue  # different model / loss: not comparable on this metric
        z = np.load(f"{res}/{d}/real_step_log.npz")
        x, y = binned(z["step"], z["pred_error"].astype(float), width=1000)
        ax.plot(x, y, color=c, lw=2, label=label)
        ends.append((y[-1], label, c, x, y))
    ends.sort(key=lambda e: e[0])
    last = -1e9
    for val, label, c, x, y in ends:
        pos = max(val, last + 4)
        label_end(ax, x, y, label, c, label_y=pos)
        last = pos
    ax.set_ylim(0, 76)
    ax.set_ylabel("one-step prediction error\nKL(real latent || predicted)")
    kfmt(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=11)
    ax.set_title("World-model prediction error on real driving (lower = better model)", loc="left", color=TEXT, fontsize=14)
    fig.savefig(f"{out}/prediction_error.png")
    plt.close(fig)


def uncertainty(res, out):
    z = np.load(f"{res}/run2-ens/real_step_log.npz")
    fig, ax = plt.subplots(figsize=(11, 4.4))
    u = z["uncertainty"].astype(float)
    x, y = binned(z["step"], u * 1000, width=1000)
    keep = x > 8000  # the first few k steps (untrained heads) are off the scale
    x, y = x[keep], y[keep]
    top = np.nanmax(y) * 1.35
    shift_marker(ax, top * 0.93)
    ax.plot(x, y, color="#f2a600", lw=2)
    pre = np.nanmean(u[(z["step"] > 40000) & (z["step"] < 50000)]) * 1000
    post = np.nanmean(u[(z["step"] >= 50000) & (z["step"] < 60000)]) * 1000
    ax.annotate(f"{post/pre:.1f}x jump when traffic changes\n(mean of 10k steps after vs before)", (51500, post),
                xytext=(62000, top * 0.72),
                arrowprops=dict(arrowstyle="->", color=TEXT2), fontsize=12, color=TEXT)
    ax.set_ylim(0, top)
    ax.set_ylabel("ensemble disagreement (x1e-3)")
    kfmt(ax)
    ax.set_xlim(8000, 102000)
    ax.set_title("STORM + ensemble: disagreement between the 5 dynamics heads", loc="left", color=TEXT, fontsize=14)
    fig.savefig(f"{out}/uncertainty.png")
    plt.close(fig)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=os.path.join(here, "..", "results"))
    p.add_argument("--out", default=os.path.join(here, "figures"))
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    learning_curves(a.results, a.out)
    prediction_error(a.results, a.out)
    uncertainty(a.results, a.out)
    print("figures in", a.out)
