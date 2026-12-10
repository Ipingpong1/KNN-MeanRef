"""Threshold (psychometric) efficiency per anomaly type for numpy detectors. Usage: python thresh.py [NPOS]"""
import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "synthetic_gate"))
from ad_core import *
NPOS = int(sys.argv[1]) if len(sys.argv) > 1 else 150
GRID = {"spike": np.geomspace(0.8, 6.0, 9), "level": np.geomspace(0.08, 1.6, 9),
        "variance": 1 + np.geomspace(0.1, 3.0, 9), "shape": np.geomspace(0.08, 1.2, 9)}
W = P

def win(s, start, w=W):
    return np.lib.stride_tricks.sliding_window_view(s[start:], w)

def zn(a):
    return (a - a.mean(1, keepdims=True))/(a.std(1, keepdims=True) + 1e-8)

def nn_dist(te, tr):
    d2 = (te**2).sum(1)[:, None] + (tr**2).sum(1)[None] - 2*te@tr.T
    return np.sqrt(np.maximum(d2.min(1), 0))

def series_scores(x):
    """Return dict detector -> series score (max over test segment)."""
    out = {k: np.empty(len(x)) for k in ("sdiff", "knn_raw", "knn_znorm", "knn_selfjoin", "movvar")}
    for i, s in enumerate(x):
        tr = win(s[:N_TR], 0); te = win(s, N_TR - W + 1)
        out["sdiff"][i] = np.abs(s[N_TR:] - s[N_TR-P:T-P]).max()
        out["knn_raw"][i] = nn_dist(te, tr).max()
        out["knn_znorm"][i] = nn_dist(zn(te), zn(tr)).max()
        allw = win(s, 0)                                   # self-join over the whole series, exclusion zone +/- W
        d2 = (allw[N_TR-W+1:]**2).sum(1)[:, None] + (allw**2).sum(1)[None] - 2*allw[N_TR-W+1:]@allw.T
        qi = np.arange(N_TR-W+1, len(allw))[:, None]; ci = np.arange(len(allw))[None]
        d2[np.abs(qi - ci) < W] = np.inf
        out["knn_selfjoin"][i] = np.sqrt(np.maximum(d2.min(1), 0)).max()
        mv = win(s, 0).var(1); mu, sd = mv[:N_TR-W].mean(), mv[:N_TR-W].std()
        out["movvar"][i] = (np.abs(mv[N_TR-W+1:] - mu)/sd).max()
    return out

def ideal_scores(typ, x, m):
    return ideal_stat(typ, x, m, None)

def a90(grid, aucs):
    aucs = np.maximum.accumulate(np.asarray(aucs))         # monotone envelope
    if aucs[-1] < 0.9:
        return np.inf
    j = np.argmax(aucs >= 0.9)
    if j == 0:
        return grid[0]
    lg = np.log(grid); f = (0.9 - aucs[j-1])/(aucs[j] - aucs[j-1] + 1e-12)
    return float(np.exp(lg[j-1] + f*(lg[j] - lg[j-1])))

if __name__ == "__main__":
    rng = np.random.default_rng(77)
    xn, mn, _ = gen("none", 0, 2*NPOS, rng)
    neg = series_scores(xn); dets = list(neg)
    res = {}
    for typ in TYPES:
        G = GRID[typ]; pos = []; ipos = []; ineg = []
        for a in G:
            xp, mp, _ = gen(typ, a, NPOS, np.random.default_rng(int(1e4*a) + hash(typ) % 1000))
            pos.append(series_scores(xp))
            st = ideal_stat(typ, np.concatenate([xp, xn]), np.concatenate([mp, mn]), a)
            ipos.append(st[:NPOS]); ineg.append(st[NPOS:])
        res[typ] = (G, pos, ipos, ineg)
    np.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), "thresh_raw.npy"),
            {"neg": neg, "res": res}, allow_pickle=True)
    brng = np.random.default_rng(3)
    eff_fn = (lambda ai, ad: (ai/ad)**2)
    print("detector thresholds a90 and threshold efficiency (95% bootstrap CI)")
    summary = {}
    for typ in TYPES:
        G, pos, ipos, ineg = res[typ]
        def thr(bp=None, bn=None):
            sel_p = (lambda v: v if bp is None else v[bp]); sel_n = (lambda v: v if bn is None else v[bn])
            ai = a90(G, [auc(sel_p(p), sel_n(n)) for p, n in zip(ipos, ineg)])
            out = {"ideal": ai}
            for d in dets:
                out[d] = a90(G, [auc(sel_p(p[d]), sel_n(neg[d])) for p in pos])
            return out
        def eff(th):
            ai = th["ideal"]
            if typ == "variance":
                return {d: ((ai-1)/(th[d]-1))**2 if np.isfinite(th[d]) else 0.0 for d in dets}
            return {d: (ai/th[d])**2 if np.isfinite(th[d]) else 0.0 for d in dets}
        th = thr(); e = eff(th)
        boots = [eff(thr(brng.integers(0, NPOS, NPOS), brng.integers(0, 2*NPOS, 2*NPOS))) for _ in range(300)]
        print(f"\n[{typ}] ideal a90 = {th['ideal']:.3f}  (grid {G[0]:.2f}..{G[-1]:.2f})")
        summary[typ] = {}
        for d in dets:
            b = np.array([bb[d] for bb in boots]); ci = np.percentile(b, [2.5, 97.5])
            summary[typ][d] = (e[d], b)
            print(f"   {d:13s} a90 {th[d]:7.3f}  eff {e[d]:.3f} [{ci[0]:.3f},{ci[1]:.3f}]")
    print("\n== Rule: z-norm vs raw kNN efficiency ratio ==")
    amp_hits = 0; shape_ok = False
    for typ in TYPES:
        er, br = summary[typ]["knn_raw"]; ez, bz = summary[typ]["knn_znorm"]
        ratio = ez/er if er > 0 else np.nan
        bratio = np.where(br > 0, bz/np.maximum(br, 1e-12), np.nan); ci = np.nanpercentile(bratio, [2.5, 97.5])
        print(f"{typ:9s} eff_znorm/eff_raw = {ratio:.3f} CI [{ci[0]:.3f},{ci[1]:.3f}]")
        if typ != "shape" and ci[1] < 0.5:
            amp_hits += 1
        if typ == "shape" and ratio >= 0.7:
            shape_ok = True
    print("amplitude types with ratio < 0.5 (upper CI):", amp_hits, "| shape ratio >= 0.7:", shape_ok)
    print("PREDICTION", "CONFIRMED" if amp_hits >= 2 and shape_ok else "FAILED")
