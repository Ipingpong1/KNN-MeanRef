"""Ideal-observer gate for anomaly detection: generators, ideal (GLRT) detectors, scoring.
Background: x_t = sin(2*pi*t/P + phase) + N(0, SIG^2), P = 50, known to the ideal observer.
Each series: clean train prefix (N_TR points) + test segment (N_TE points). Positive = one anomaly in the test segment."""
import numpy as np
from scipy.stats import norm, rankdata

P, SIG = 50, 0.3
N_TR, N_TE = 2000, 1000
T = N_TR + N_TE
L_LEVEL, L_VAR = 50, 100
TYPES = ["spike", "level", "variance", "shape"]
tt = np.arange(T, dtype=float)

def background(n, rng):
    ph = rng.uniform(0, 2*np.pi, n)
    return np.sin(2*np.pi*tt[None]/P + ph[:, None]), ph

def gen(typ, a, n, rng):
    """Returns x [n,T], mean m [n,T] (background), loc [n] (anomaly start in absolute index, -1 if none)."""
    m, ph = background(n, rng)
    e = SIG*rng.standard_normal((n, T))
    loc = np.full(n, -1)
    if typ == "none":
        return m + e, m, loc
    loc = rng.integers(N_TR + 100, T - 150, n)
    x = m + e
    for i in range(n):
        l = loc[i]
        if typ == "spike":
            x[i, l] += a*rng.choice([-1, 1])
        elif typ == "level":
            x[i, l:l+L_LEVEL] += a*rng.choice([-1, 1])
        elif typ == "variance":
            x[i, l:l+L_VAR] = m[i, l:l+L_VAR] + a*e[i, l:l+L_VAR]          # noise sd SIG -> a*SIG
        elif typ == "shape":                                              # one period at double frequency, blended by a
            seg = np.sin(2*np.pi*2*tt[l:l+P]/P + ph[i])
            x[i, l:l+P] = (1-a)*m[i, l:l+P] + a*seg + e[i, l:l+P]
    return x, m, loc

def ideal_stat(typ, x, m, a):
    """GLRT over unknown location (and sign) with known background and noise sd. Uses test segment only."""
    r = (x - m)[:, N_TR:]/SIG
    if typ == "spike":
        return np.abs(r).max(1)
    if typ == "level":
        c = np.cumsum(np.pad(r, ((0, 0), (1, 0))), 1)
        w = (c[:, L_LEVEL:] - c[:, :-L_LEVEL])/np.sqrt(L_LEVEL)
        return np.abs(w).max(1)
    if typ == "variance":
        c = np.cumsum(np.pad(r**2, ((0, 0), (1, 0))), 1)
        return (c[:, L_VAR:] - c[:, :-L_VAR]).max(1)
    if typ == "shape":                                                    # matched filter, known deviation shape per location
        n = x.shape[0]
        best = np.full(n, -np.inf)
        for i in range(n):
            # background phase recovered exactly from m: m_t = sin(2*pi*t/P + ph)
            phi = np.arctan2(m[i, 0], (m[i, 1] - m[i, 0]*np.cos(2*np.pi/P))/np.sin(2*np.pi/P))
            locs = np.arange(N_TR, T - P + 1)
            idx = locs[:, None] + np.arange(P)[None]
            d = np.sin(2*np.pi*2*tt[idx]/P + phi) - np.sin(2*np.pi*tt[idx]/P + phi)   # deviation per unit a
            rr = (x[i] - m[i])[idx]/SIG
            best[i] = ((rr*d).sum(1)/np.sqrt((d**2).sum(1))).max()
        return best
    raise ValueError(typ)

# ------------------------------------------------ simple reference detectors (point scores over the test segment)
def det_seasonal_diff(x):
    """One-liner: |x_t - x_{t-P}|."""
    return np.abs(x[:, N_TR:] - x[:, N_TR-P:T-P])

def det_subknn(x, w=P, k=1, stride_train=1):
    """Sub-KNN: distance of each test window to its nearest train window (raw values, all train windows)."""
    out = np.empty((x.shape[0], N_TE))
    for i, s in enumerate(x):
        tr = np.lib.stride_tricks.sliding_window_view(s[:N_TR], w)[::stride_train]
        te = np.lib.stride_tricks.sliding_window_view(s[N_TR-w+1:], w)       # window ending at each test point
        d2 = (te**2).sum(1)[:, None] + (tr**2).sum(1)[None] - 2*te@tr.T
        out[i] = np.sqrt(np.maximum(np.sort(d2, 1)[:, k-1], 0))
    return out

def series_score(point_scores):
    return point_scores.max(1)

def auc(pos, neg):
    r = rankdata(np.concatenate([pos, neg]))
    return (r[:len(pos)].sum() - len(pos)*(len(pos)+1)/2)/(len(pos)*len(neg))

def d_a(a):
    return np.sqrt(2)*norm.ppf(np.clip(a, 1e-4, 1-1e-4))
