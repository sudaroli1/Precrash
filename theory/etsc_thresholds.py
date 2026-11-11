#!/usr/bin/env python3
"""
Reproduces Table 2: trivial controls on the early time-series classification
benchmark suite of Akasiadis et al. (arXiv:2203.01628).

The control announces the majority class after reading one timestep. It is
scored by the metric that suite uses, taken verbatim from the authors'
released implementation (github.com/xarakas/ETSC, ets/algorithms/utils.py):

    def harmonic_mean(acc, earl):
        return (2 * (1 - earl) * acc) / ((1 - earl) + acc)

with earliness = points consumed / series length, and `acc` plain accuracy.

e_star is the earliness past which no method beats the control at any
accuracy. Since the best a method can score at earliness e is
harmonic_mean(1, e) = 2(1-e)/(2-e), setting that at or below the control's
score and solving gives e_star = 2(1 - h0) / (2 - h0).

    python3 etsc_thresholds.py
"""

# name, series length L, number of classes, class-imbalance ratio.
# All values as published in Table 3 of arXiv:2203.01628.
BENCHMARKS = [
    ("Biological",             49, 2, 5.37),
    ("DodgerLoopWeekend",     288, 2, 2.43),
    ("SharePriceIncrease",     60, 2, 2.19),
    ("HouseTwenty",          2000, 2, 1.27),
    ("Maritime",               30, 2, 1.31),
    ("DodgerLoopGame",        288, 2, 1.07),
    ("PowerCons",             144, 2, 1.00),
    ("BasicMotions",          100, 4, 1.00),
    ("PickupGestureWiimoteZ", 361, 10, 1.00),
]
# DodgerLoopDay, PLAID and LSST are excluded: they have more than two classes
# and are not balanced, so the published imbalance ratio (most populated class
# divided by least populated) does not determine the majority-class share.


def harmonic_mean(acc, earliness):
    """The metric, exactly as the ETSC implementation defines it."""
    return (2 * (1 - earliness) * acc) / ((1 - earliness) + acc)


def majority_share(n_classes, imbalance_ratio):
    """Share of the most common class.

    For two classes the imbalance ratio r = n_max / n_min pins it exactly at
    r / (1 + r). For balanced multi-class data (r = 1) it is 1 / k. Any other
    multi-class case needs the per-class counts, which are not published.
    """
    if n_classes == 2:
        return imbalance_ratio / (1 + imbalance_ratio)
    if imbalance_ratio == 1.0:
        return 1.0 / n_classes
    raise ValueError("majority share is not determined by the imbalance ratio")


def e_star(control_score):
    """Earliness past which no method beats a control scoring `control_score`."""
    return 2 * (1 - control_score) / (2 - control_score)


def main():
    print(f"{'dataset':<24}{'L':>6}{'classes':>9}{'majority':>10}"
          f"{'control':>9}{'e*':>8}")
    print("-" * 66)
    for name, length, k, ratio in BENCHMARKS:
        majority = majority_share(k, ratio)
        control = harmonic_mean(majority, 1.0 / length)
        print(f"{name:<24}{length:>6}{k:>9}{majority:>10.3f}"
              f"{control:>9.3f}{e_star(control):>8.3f}")
    print()
    print("e* is the earliness past which a majority-class guess made after")
    print("one timestep cannot be beaten by any method, however accurate.")
    print()
    print("Sanity check: on balanced two-class data e* should be 0.5 when the")
    print("series is long enough that reading one point costs nothing.")
    for length in (100, 1000, 100000):
        c = harmonic_mean(0.5, 1.0 / length)
        print(f"  L={length:<7} control={c:.4f}  e*={e_star(c):.4f}")


if __name__ == "__main__":
    main()
