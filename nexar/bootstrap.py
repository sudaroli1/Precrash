"""
Bootstrap confidence intervals over clips.

The paper's pivotal comparison rests on 0.504 against 0.500 AUC on 300 clips,
and on 14 detections of 150. Those are small numbers and the paper currently
states them without any interval, which is the first thing a referee will say.

The resampling unit is the CLIP, not the frame. Frames within a clip are
strongly dependent -- a risk curve is a smooth function of time -- so a
frame-level bootstrap would pretend to far more information than 300 clips
carry and would produce intervals several times too narrow.

Paired differences are bootstrapped on the same resamples, because the question
is not "is the metadata control above zero" but "does it beat the sighted
model on the SAME clips". A paired interval answers that; two separate
intervals do not.

Implementation note: everything is precomputed per clip on a fixed threshold
grid, so each resample is a matrix multiply by the multinomial clip weights
rather than a re-sweep. B=2000 then costs seconds instead of hours.

  python3 bootstrap.py [B]
"""
from __future__ import annotations

import json, sys, time
import numpy as np, pandas as pd, pathlib
import controls, model
from logreg import LogReg

ROOT = pathlib.Path(__file__).parent
OUT, FEAT = ROOT / "out", ROOT / "out" / "f75"
DUTY_CAP, FPR_CAP = 0.10, 0.10
MAXT = 4000          # threshold grid size per submission


def auc_rank(y, s):
    npos, nneg = int(y.sum()), int((1 - y).sum())
    if not npos or not nneg:
        return np.nan
    o = np.argsort(s, kind="mergesort")
    r = np.empty(len(s)); sr = s[o]; i = 0
    while i < len(sr):
        j = i
        while j + 1 < len(sr) and sr[j + 1] == sr[i]:
            j += 1
        r[o[i:j + 1]] = 0.5 * (i + j) + 1
        i = j + 1
    return (r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def grid_for(cur, man):
    """Thresholds taken from the submission's OWN values, not a uniform grid.

    A uniform grid of 1001 points put coverage@duty10 for the metadata control
    at 0.058 where the exact sweep gives 0.086: that curve takes one value per
    clip, all clustered, so a regular grid never lands on the operating point
    that matters. Using the submission's own values (or quantiles of them when
    there are too many to hold) reproduces the point estimate exactly.
    """
    allv = np.concatenate([np.asarray(cur[i], np.float64).ravel()
                           for i in man.id])
    vals = np.unique(allv)
    if len(vals) > MAXT:
        vals = np.unique(np.quantile(vals, np.linspace(0, 1, MAXT)))
    # The FPR-constrained operating point is set by CLIP scores, so those exact
    # values must be in the grid or the sweep lands beside the optimum: without
    # them the sighted model's conditioned earliness came out 0.0085 against
    # the exact 0.0143.
    clip_max = np.array([np.asarray(cur[i], np.float64).max() for i in man.id])
    vals = np.unique(np.concatenate([vals, clip_max]))
    # one threshold just below each value, so "> threshold" can select it
    return np.r_[np.nextafter(vals, -np.inf), vals.max() + 1.0]


def precompute(cur, man, TH):
    """Per-clip quantities on the threshold grid. Resample-independent."""
    n, T = len(man), len(TH)
    score = np.zeros(n)
    actc = np.zeros((n, T)); actn = np.zeros(n)
    nonc = np.zeros((n, T)); nonn = np.zeros(n)
    earl = np.zeros((n, T)); det = np.zeros((n, T))
    for i, r in enumerate(man.itertuples(index=False)):
        p = np.asarray(cur[r.id], np.float64)
        score[i] = p.max()
        det[i] = (p.max() > TH).astype(float)
        t = np.arange(len(p)) / r.fps
        if r.target == 1:
            w = (t >= r.t_alert_s) & (t <= r.t_event_s)
            a = np.sort(p[w]); b = np.sort(p[t < r.t_alert_s])
            # First crossing as a function of threshold, in one pass: the
            # running maximum m is non-decreasing, and p exceeds TH somewhere
            # at or before j exactly when m[j] does, so searchsorted gives the
            # first crossing index for every threshold at once.
            m = np.maximum.accumulate(p)
            fi = np.searchsorted(m, TH, side="right")
            crossed = fi < len(p)
            tc = np.where(crossed, fi / r.fps, np.inf)
            e = np.where(crossed & (tc <= r.t_event_s),
                         (r.t_event_s - tc) / max(r.t_event_s, 1e-12), 0.0)
            earl[i] = np.clip(e, 0.0, 1.0)
        else:
            a = np.zeros(0); b = np.sort(p)
        actn[i] = len(a); nonn[i] = len(b)
        if len(a):
            actc[i] = len(a) - np.searchsorted(a, TH, "right")
        if len(b):
            nonc[i] = len(b) - np.searchsorted(b, TH, "right")
    return dict(score=score, actc=actc, actn=actn, nonc=nonc, nonn=nonn,
                earl=earl, det=det)


def stats_from_weights(P, W, y):
    """Coverage@duty cap and earliness@FPR cap for every resample at once."""
    pos, neg = (y == 1), (y == 0)
    cov = (W @ P["actc"]) / np.maximum(W @ P["actn"], 1e-12)[:, None]
    dut = (W @ P["nonc"]) / np.maximum(W @ P["nonn"], 1e-12)[:, None]
    covcap = np.where(dut <= DUTY_CAP + 1e-12, cov, -1.0).max(axis=1)
    covcap = np.maximum(covcap, 0.0)

    nneg = (W[:, neg] @ np.ones(neg.sum()))
    fpr = (W[:, neg] @ P["det"][neg]) / np.maximum(nneg, 1e-12)[:, None]
    rec = (W[:, pos] @ P["det"][pos]) / np.maximum(
        (W[:, pos] @ np.ones(pos.sum())), 1e-12)[:, None]
    ok = fpr <= FPR_CAP + 1e-12
    k = np.where(ok, rec, -1.0).argmax(axis=1)            # best recall at cap
    rows = np.arange(len(W))
    ntta = (W[:, pos] @ P["earl"][pos])[rows, k] / np.maximum(
        (W[:, pos] @ np.ones(pos.sum())), 1e-12)
    return covcap, ntta


def ci(v, lo=2.5, hi=97.5):
    return float(np.percentile(v, lo)), float(np.percentile(v, hi))


def main():
    B = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    rng = np.random.default_rng(20261006)
    man = pd.read_csv(OUT / "manifest.csv", dtype={"id": str})
    have = {p.stem for p in FEAT.glob("*.npz")}
    man = man[(man.split != "unused") & (man.id.isin(have))]
    tr = man[man.split == "train"]
    te = man[man.split == "test"].reset_index(drop=True)
    y = te.target.to_numpy().astype(int)

    Xs, ys = [], []
    for r in tr.itertuples(index=False):
        f = np.load(FEAT / f"{r.id}.npz")["f"]
        Xs.append(model.causal_features(f))
        ys.append(model.targets(len(f), r.target, r.t_alert_s, r.t_event_s))
    clf = LogReg(l2=10.0).fit(np.vstack(Xs), np.concatenate(ys))
    sighted = {}
    for r in te.itertuples(index=False):
        f = np.load(FEAT / f"{r.id}.npz")["f"]
        sighted[r.id] = model.to_frame_grid(
            clf.predict_proba(model.causal_features(f)),
            int(r.n_frames), float(r.fps))
    mf = lambda d: np.c_[d.fps.to_numpy(float), (d.n_frames / d.fps).to_numpy(float)]
    mclf = LogReg(l2=1.0).fit(mf(tr), tr.target.to_numpy(float))
    mp = mclf.predict_proba(mf(te))
    meta = {r.id: np.full(int(r.n_frames), mp[i], np.float64)
            for i, r in enumerate(te.itertuples(index=False))}

    subs = {"constant_0.51": controls.build("constant_0.51", te),
            "ramp_0_to_1": controls.build("ramp_0_to_1", te),
            "metadata_only": meta, "sighted_causal": sighted}

    t0 = time.time()
    P = {k: precompute(v, te, grid_for(v, te)) for k, v in subs.items()}
    print(f"  precompute {time.time()-t0:.0f}s", flush=True)

    n = len(te)
    W = rng.multinomial(n, np.full(n, 1 / n), size=B).astype(float)
    idx = [np.repeat(np.arange(n), W[b].astype(int)) for b in range(B)]

    res, draws = {}, {}
    for k, Pk in P.items():
        cov, ntta = stats_from_weights(Pk, W, y)
        aucs = np.array([auc_rank(y[i], Pk["score"][i]) for i in idx])
        draws[k] = dict(cov=cov, ntta=ntta, auc=aucs)
        res[k] = {
            "AUC": [float(auc_rank(y, Pk["score"]))] + list(ci(aucs)),
            "coverage@duty10": [float(stats_from_weights(Pk, np.ones((1, n)), y)[0][0])] + list(ci(cov)),
            "nTTA@FPR10": [float(stats_from_weights(Pk, np.ones((1, n)), y)[1][0])] + list(ci(ntta)),
        }

    d = draws["metadata_only"]["ntta"] - draws["sighted_causal"]["ntta"]
    e = draws["sighted_causal"]["cov"] - draws["metadata_only"]["cov"]
    res["_paired"] = {
        "nTTA@FPR10 metadata - sighted": [float(np.mean(d))] + list(ci(d))
            + [float((d <= 0).mean())],
        "coverage@duty10 sighted - metadata": [float(np.mean(e))] + list(ci(e))
            + [float((e <= 0).mean())],
    }
    (OUT / "bootstrap.json").write_text(json.dumps(res, indent=2))

    print(f"\nB={B}, resampling clips (n={n})\n")
    print(f"{'submission':18s} {'statistic':20s} {'point':>8s} {'95% CI':>20s}")
    for k in subs:
        for s, v in res[k].items():
            print(f"{k:18s} {s:20s} {v[0]:8.4f}   [{v[1]:.4f}, {v[2]:.4f}]")
    print("\npaired differences on the same resamples:")
    for s, v in res["_paired"].items():
        print(f"  {s:38s} {v[0]:+.4f}  [{v[1]:+.4f}, {v[2]:+.4f}]  "
              f"P(diff<=0)={v[3]:.3f}")
    print(f"\ntotal {time.time()-t0:.0f}s -> {OUT/'bootstrap.json'}")


if __name__ == "__main__":
    main()
