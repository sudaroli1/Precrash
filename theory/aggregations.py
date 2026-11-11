#!/usr/bin/env python3
"""
Reproduces Table 1: the earliness past which a trivial control is unbeatable,
for ten ways of combining accuracy with promptness.

Theorem 1 says that for any aggregation g(D, P) that is symmetric and
non-decreasing in each argument, no submission beats a control scoring
g(D_c, 1) once earliness reaches 1 - D_c.  This script checks that claim
numerically by bisection, making no use of the theorem itself.

    python3 aggregations.py
"""
from math import sqrt, log

# Every rule below is symmetric: g(a, b) == g(b, a).
AGGREGATIONS = {
    "harmonic mean":   lambda d, p: 0.0 if d + p == 0 else 2 * d * p / (d + p),
    "geometric mean":  lambda d, p: sqrt(d * p),
    "arithmetic mean": lambda d, p: (d + p) / 2,
    "quadratic mean":  lambda d, p: sqrt((d * d + p * p) / 2),
    "minimum":         lambda d, p: min(d, p),
    "product":         lambda d, p: d * p,
    "soft minimum":    lambda d, p: 0.0 if d * p == 0
                                    else (0.5 * (d ** -3 + p ** -3)) ** (-1 / 3),
    "log-sum":         lambda d, p: log(1 + d) + log(1 + p),
    "sum of cubes":    lambda d, p: d ** 3 + p ** 3,
    # Non-decreasing but NOT strictly increasing: it ignores the smaller
    # argument. The control is then never beaten at any earliness, so the
    # tight threshold is 0. A worse case, not a counterexample.
    "maximum":         lambda d, p: max(d, p),
}

CHANCE_LEVELS = (0.500, 0.600, 0.708, 0.843, 0.950)


def tight_threshold(g, d_chance, tol=1e-12):
    """Smallest earliness at which a PERFECT method stops beating the control.

    The control commits immediately, so its promptness is 1 and it scores
    g(d_chance, 1). A perfect method at earliness e scores g(1, 1 - e).
    """
    control = g(d_chance, 1.0)
    if g(1.0, 1.0) <= control:          # control unbeatable even at e = 0
        return 0.0
    lo, hi = 0.0, 1.0
    while hi - lo > tol:
        mid = (lo + hi) / 2
        if g(1.0, 1.0 - mid) > control:  # perfect method still ahead
            lo = mid
        else:
            hi = mid
    return lo


def main():
    header = "".join(f"{d:>8.3f}" for d in CHANCE_LEVELS)
    print(f"{'combination rule':<20}{header}")
    print("-" * (20 + 8 * len(CHANCE_LEVELS)))

    strict = [k for k in AGGREGATIONS if k != "maximum"]
    mismatches = 0
    for name in strict:
        g = AGGREGATIONS[name]
        row = f"{name:<20}"
        for d in CHANCE_LEVELS:
            e = tight_threshold(g, d)
            if abs(e - (1 - d)) > 1e-6:
                mismatches += 1
                row += f"{e:>7.3f}*"
            else:
                row += f"{e:>8.3f}"
        print(row)

    print("-" * (20 + 8 * len(CHANCE_LEVELS)))
    print(f"{'predicted 1 - D_c':<20}" + "".join(f"{1-d:>8.3f}"
                                                 for d in CHANCE_LEVELS))
    print()
    g = AGGREGATIONS["maximum"]
    print(f"{'maximum':<20}" + "".join(f"{tight_threshold(g, d):>8.3f}"
                                       for d in CHANCE_LEVELS))
    print()
    if mismatches:
        raise SystemExit(f"{mismatches} strictly increasing rules disagree "
                         f"with Theorem 1")
    print("All strictly increasing rules agree with 1 - D_c, as "
          "Corollary 1 requires.")


if __name__ == "__main__":
    main()
