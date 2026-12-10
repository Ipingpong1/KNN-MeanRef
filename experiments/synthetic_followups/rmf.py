"""Follow-up 2/3: kNN ceilings and the residual matched-filter (RMF) detector. Usage: python rmf.py [NPOS]"""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "synthetic_gate"))
from ad_core import *
from thresh import GRID, win, nn_dist, a90
K, W = 10, P
LS = (10, 25, 50)

def window_stats(r):
    """r [n, W] residual windows -> stats [n, 5]: maxres, level L=10,25,50, energy."""
    c = np.cumsum(np.pad(r, ((0, 0), (1, 0))), 1)
    out = [np.abs(r).max(1)]
    for L in LS:
        out.append((np.abs(c[:, L:] - c[:, :-L])/np.sqrt(L)).max(1))
    out.append((r**2).sum(1))
    return np.stack(out, 1)

def knn_ref(q, base, k, excl=None):
    d2 = (q**2).sum(1)[:, None] + (base**2).sum(1)[None] - 2*q@base.T
    if excl is not None:
        d2[excl] = np.inf
    idx = np.argpartition(d2, k, axis=1)[:, :k] if k > 1 else d2.argmin(1)[:, None]
    return base[idx].mean(1), np.sqrt(np.maximum(np.take_along_axis(d2, idx, 1).min(1), 0))

def scores(x):
    names = ("knn_raw", "nn1_maxres", "k10_maxres", "k10_dist", "rmf")
    out = {k: np.empty(len(x)) for k in names}
    for i, s in enumerate(x):
        tr = win(s[:N_TR], 0); te = win(s, N_TR - W + 1)
        ref1, d1 = knn_ref(te, tr, 1)
        refk, _ = knn_ref(te, tr, K)
        out["knn_raw"][i] = d1.max()
        out["nn1_maxres"][i] = np.abs(te - ref1).max()
        rk = te - refk
        out["k10_maxres"][i] = np.abs(rk).max()
        out["k10_dist"][i] = np.sqrt((rk**2).sum(1)).max()
        # calibration on the prefix: train windows vs other train windows (exclusion zone +/- W), stride 5 for speed
        sub = np.arange(0, len(tr), 5)
        excl = np.abs(sub[:, None] - np.arange(len(tr))[None]) < W
        refc, _ = knn_ref(tr[sub], tr, K, excl)
        cs = window_stats(tr[sub] - refc); mu, sd = cs.mean(0), cs.std(0) + 1e-9
        out["rmf"][i] = ((window_stats(rk) - mu)/sd).max()
    return out

if __name__ == "__main__":
    NPOS = int(sys.argv[1]) if len(sys.argv) > 1 else 150
    rng = np.random.default_rng(77)
    xn, mn, _ = gen("none", 0, 2*NPOS, rng)
    neg = scores(xn); dets = list(neg)
    tr_ = np.arange(N_TR); Z = np.stack([np.sin(2*np.pi*tr_/P), np.cos(2*np.pi*tr_/P), np.ones(N_TR)], 1)
    Zf = np.stack([np.sin(2*np.pi*tt/P), np.cos(2*np.pi*tt/P), np.ones(T)], 1)
    plug = lambda x: (Zf @ np.linalg.lstsq(Z, x[:, :N_TR].T, rcond=None)[0]).T
    brng = np.random.default_rng(3); summ = {}
    for typ in TYPES:
        G = GRID[typ]; pos = []; ip = []; inn = []; pp = []; pn = []
        for a in G:
            xp, mp, _ = gen(typ, a, NPOS, np.random.default_rng(int(1e4*a) + hash(typ) % 1000))
            pos.append(scores(xp))
            X2 = np.concatenate([xp, xn])
            st = ideal_stat(typ, X2, np.concatenate([mp, mn]), a); ip.append(st[:NPOS]); inn.append(st[NPOS:])
            sp = ideal_stat(typ, X2, plug(X2), a); pp.append(sp[:NPOS]); pn.append(sp[NPOS:])
        def thr(bp=None, bn=None):
            P_ = (lambda v: v if bp is None else v[bp]); N_ = (lambda v: v if bn is None else v[bn])
            o = {"ideal": a90(G, [auc(P_(p), N_(n)) for p, n in zip(ip, inn)]),
                 "plugin": a90(G, [auc(P_(p), N_(n)) for p, n in zip(pp, pn)])}
            for d in dets:
                o[d] = a90(G, [auc(P_(p[d]), N_(neg[d])) for p in pos])
            return o
        def eff(th):
            ai = th["ideal"]; f = (lambda v: v - 1) if typ == "variance" else (lambda v: v)
            return {d: (f(ai)/f(th[d]))**2 if np.isfinite(th[d]) else 0.0 for d in dets + ["plugin"]}
        th = thr(); e = eff(th)
        boots = [eff(thr(brng.integers(0, NPOS, NPOS), brng.integers(0, 2*NPOS, 2*NPOS))) for _ in range(300)]
        print(f"\n[{typ}] ideal a90 = {th['ideal']:.3f}", flush=True); summ[typ] = {}
        for d in dets + ["plugin"]:
            b = np.array([bb[d] for bb in boots]); ci = np.percentile(b, [2.5, 97.5]); summ[typ][d] = (e[d], ci)
            print(f"   {d:11s} a90 {th[d]:7.3f}  eff {e[d]:.3f} [{ci[0]:.3f},{ci[1]:.3f}]", flush=True)
    print("\n== Predictions ==")
    e1 = summ["spike"]["nn1_maxres"][0]; print(f"P1 nn1_maxres spike eff {e1:.3f} in [0.35,0.60]:", 0.35 <= e1 <= 0.60)
    e2 = summ["spike"]["k10_maxres"][0]; print(f"P2 k10_maxres spike eff {e2:.3f} >= 0.75:", e2 >= 0.75)
    n15 = sum(summ[t]["rmf"][0] >= 1.5*summ[t]["knn_raw"][0] for t in TYPES)
    n05 = sum(summ[t]["rmf"][0] >= 0.5 for t in TYPES)
    print(f"P3 RMF >= 1.5x knn_raw on {n15}/4 types, RMF >= 0.5 on {n05}/4 types:", n15 >= 3 and n05 >= 3)
