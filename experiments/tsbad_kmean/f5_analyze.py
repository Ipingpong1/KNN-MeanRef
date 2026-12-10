"""PREREG_F5_F6.md, F5: is the V2 - B0 gain concentrated on point-like anomalies? Uses per_series.csv (F4) + Eval labels."""
import os, numpy as np, pandas as pd
from scipy.stats import spearmanr
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(os.path.dirname(HERE)), "overnight-dec9", "tsbad", "data", "TSB-AD-U")
d = pd.read_csv(os.path.join(HERE, "per_series.csv"))
med, nseg = [], []
for fn in d.file:
    y = pd.read_csv(os.path.join(DATA, fn)).dropna()["Label"].values.astype(int)
    e = np.diff(np.concatenate([[0], y, [0]])); L = np.where(e == -1)[0] - np.where(e == 1)[0]   # maximal runs of 1
    med.append(float(np.median(L))); nseg.append(len(L))
d["med_len"] = med; d["n_seg"] = nseg; d["ratio"] = d.med_len / d.w; d["gain"] = d.V2 - d.B0
d["group"] = np.where(d.med_len <= 3, "short(<=3)", np.where(d.med_len > d.w, "long(>w)", "between"))
d.to_csv(os.path.join(HERE, "f5_per_series.csv"), index=False)
rng = np.random.default_rng(0); n = len(d); idx = rng.integers(0, n, (1000, n))
g = d.gain.values; grp = d.group.values
print(f"series: {n}")
print(f"{'group':12s} {'n':>4s} {'mean B0':>8s} {'mean V2':>8s} {'mean gain V2-B0 [95% CI]':>30s} {'median len':>11s} {'median len/w':>13s}")
for k in ("short(<=3)", "between", "long(>w)"):
    m = grp == k
    bs = np.array([g[i][m[i]].mean() if m[i].any() else np.nan for i in idx]); ci = np.nanpercentile(bs, [2.5, 97.5])
    print(f"{k:12s} {m.sum():4d} {d.B0[m].mean():8.4f} {d.V2[m].mean():8.4f} {g[m].mean():+12.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] {d.med_len[m].median():11.1f} {d.ratio[m].median():13.2f}")
s, l = grp == "short(<=3)", grp == "long(>w)"
diff = g[s].mean() - g[l].mean()
bs = np.array([g[i][s[i]].mean() - g[i][l[i]].mean() for i in idx if s[i].any() and l[i].any()]); ci = np.percentile(bs, [2.5, 97.5])
print(f"\ndifference of mean gains, short - long: {diff:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]  ({len(bs)} valid draws)")
rho, p = spearmanr(g, np.log(d.med_len.values))
print(f"Spearman(gain, log median anomaly length): rho {rho:+.3f}, p {p:.3g} (predicted negative)")
rho2, p2 = spearmanr(g, np.log(d.ratio.values))
print(f"Spearman(gain, log(median length / w)):   rho {rho2:+.3f}, p {p2:.3g} (descriptive)")
ok = diff >= 0.03 and (ci[0] > 0 or ci[1] < 0)
print("P5 (difference >= 0.03, CI excludes 0):", "HOLDS" if ok else "FAILS -> KILL (gain not explained by the mechanism)")
print("\nshort group by source:"); print(d[s].groupby(d.file.str.split("_").str[1]).agg(n=("gain", "size"), gain=("gain", "mean"), B0=("B0", "mean"), V2=("V2", "mean")).round(3).to_string())
