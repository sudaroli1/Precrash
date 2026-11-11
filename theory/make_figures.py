#!/usr/bin/env python3
"""
Two new figures for the DMKD manuscript.

fig_threshold.png  The theorem made visible. For any symmetric combination of
                   accuracy and promptness, a submission that reads nothing is
                   unbeatable once earliness passes 1 - (majority class share).
                   The nine benchmarks of the ETSC suite are marked on it,
                   together with the earliness that published methods report.

fig_duty.png       What the published metric costs in deployment. Coverage of
                   the annotated actionable window against the share of
                   ordinary driving time spent alarming, over the range a
                   warning system could actually occupy.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, RED, GREY = "#1f77b4", "#c0392b", "0.45"

# ---------------------------------------------------------------- figure 3
# dataset, series length, n classes, imbalance ratio  (arXiv 2203.01628 Tab.3)
BENCH = [("Biological", 49, 2, 5.37), ("DodgerLoopGame", 288, 2, 1.07),
         ("DodgerLoopWeekend", 288, 2, 2.43), ("HouseTwenty", 2000, 2, 1.27),
         ("Maritime", 30, 2, 1.31), ("PowerCons", 144, 2, 1.00),
         ("SharePriceIncrease", 60, 2, 2.19), ("BasicMotions", 100, 4, 1.00),
         ("PickupGestureWiimoteZ", 361, 10, 1.00)]


def majority(k, imb):
    return imb / (1 + imb) if k == 2 else 1.0 / k


def fig_threshold(path="fig_threshold.png"):
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    p = np.linspace(0.10, 0.99, 400)
    ax.plot(p, 1 - p, color=BLUE, lw=2.2, zorder=3)

    ax.fill_between(p, 1 - p, 1.0, color=RED, alpha=0.10, zorder=1)
    ax.fill_between(p, 0.0, 1 - p, color="#2e8b57", alpha=0.08, zorder=1)

    ax.text(0.62, 0.74, "a submission that reads nothing\ncannot be beaten here",
            color=RED, fontsize=9.5, ha="center", va="center", zorder=4)
    ax.text(0.30, 0.13, "a method can still win here",
            color="#20603d", fontsize=9.5, ha="center", va="center", zorder=4)

    # the range of earliness that published ETSC methods actually report
    ax.axhspan(0.30, 0.60, color=GREY, alpha=0.18, zorder=2)
    ax.text(0.145, 0.455, "earliness most published\nmethods report",
            fontsize=8.2, ha="left", va="center", color="0.3", zorder=4)

    for name, L, k, imb in BENCH:
        m = majority(k, imb)
        ax.plot([m], [1 - m], "o", color=BLUE, ms=5.5, zorder=5)
    for (name, L, k, imb), (dx, dy, ha) in zip(
            [BENCH[0], BENCH[2], BENCH[6], BENCH[5]],
            [(0.055, -0.10, "left"), (-0.05, 0.10, "right"),
             (0.07, 0.07, "left"), (-0.05, -0.09, "right")]):
        m = majority(k, imb)
        ax.annotate(name, xy=(m, 1 - m), xytext=(m + dx, 1 - m + dy),
                    fontsize=8.2, ha=ha, color="0.15",
                    arrowprops=dict(arrowstyle="-", lw=0.7, color="0.5"))

    ax.set_xlabel("Majority-class share of the data")
    ax.set_ylabel("Earliness  (fraction of the input observed)")
    ax.set_xlim(0.08, 1.01)
    ax.set_ylim(0, 0.95)
    ax.grid(color="0.92", lw=0.7)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=400)
    print(f"wrote {path}")


# ---------------------------------------------------------------- figure 4
# measured by nexar/sweep_duty.py on the 300 held-out clips
CAPS = np.array([0.002, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20])
SWEEP = {
    "sighted model (reads the video)": ([0.013, 0.033, 0.058, 0.099,
                                         0.191, 0.283, 0.451], BLUE, "-", "o"),
    "metadata only (reads the file header)": ([0.000, 0.011, 0.030, 0.034,
                                               0.058, 0.085, 0.174],
                                              "#7f7f7f", "--", "s"),
    "constant 0.51 (reads nothing)": ([0.0] * 7, RED, "-", "^"),
}


def fig_duty(path="fig_duty.png"):
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    for label, (vals, c, ls, mk) in SWEEP.items():
        ax.plot(CAPS * 100, vals, ls, color=c, marker=mk, ms=5, lw=1.8,
                label=label, zorder=3)

    ax.set_xscale("log")
    ax.set_xlabel("Share of ordinary driving time spent alarming  (%)")
    ax.set_ylabel("Coverage of the actionable window")
    ax.set_xticks([0.2, 0.5, 1, 2, 5, 10, 20])
    ax.set_xticklabels(["0.2", "0.5", "1", "2", "5", "10", "20"])
    ax.set_ylim(-0.02, 0.50)

    sec = ax.secondary_xaxis("top", functions=(lambda x: x * 0.6,
                                               lambda x: x / 0.6))
    sec.set_xlabel("minutes of alarm per hour of driving", fontsize=9)
    sec.set_xticks([0.12, 0.3, 0.6, 1.2, 3.0, 6.0, 12.0])
    sec.set_xticklabels(["0.12", "0.3", "0.6", "1.2", "3", "6", "12"],
                        fontsize=8.5)
    sec.minorticks_off()

    ax.annotate("the constant delivers nothing\nat every operating point",
                xy=(1.0, 0.0), xytext=(2.6, 0.055), fontsize=9, color=RED,
                arrowprops=dict(arrowstyle="->", lw=0.9, color=RED))

    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.grid(color="0.92", lw=0.7)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=400)
    print(f"wrote {path}")


if __name__ == "__main__":
    fig_threshold()
    fig_duty()
