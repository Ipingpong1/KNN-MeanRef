"""Apply PREREG_TSBAD_KMEAN.md: means, B0 reproduction check, paired bootstrap over series (1000 draws), P4a / P4b."""
import json, glob, os, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
H5 = os.path.join(os.path.dirname(os.path.dirname(HERE)), "overnight-dec9", "tsbad")
rows = {}
for f in sorted(glob.glob(os.path.join(HERE, "results", "part*.jsonl"))):
    for l in open(f):
        d = json.loads(l); rows[d["file"]] = d
files = list(pd.read_csv(os.path.join(H5, "TSB-AD-U-Eva.csv"))["file_name"])
d = pd.DataFrame([rows[f] for f in files if f in rows])
d.to_csv(os.path.join(HERE, "per_series.csv"), index=False)
ARMS = ["B0", "V1", "V2", "V3", "V4"]
print(f"series: {len(d)} of {len(files)} on the Eval list; missing: {[f for f in files if f not in rows]}")

ref = {}
for l in open(os.path.join(H5, "results", "protocol.jsonl")):
    r = json.loads(l); ref[r["file"]] = r["U2"]
u2 = d["file"].map(ref)
print("\n== B0 reproduction (overnight arm U2, results/protocol.jsonl) ==")
print(f"overnight U2 mean VUS-PR on these series {u2.mean():.4f} | B0 here {d.B0.mean():.4f} | diff {d.B0.mean()-u2.mean():+.5f} | "
      f"max per-series |diff| {(d.B0-u2).abs().max():.2e}")
print("REPRODUCTION:", "PASS" if abs(d.B0.mean() - u2.mean()) < 0.01 else "FAIL (stop)")

print("\n== Mean over series ==")
print(f"{'arm':4s} {'VUS-PR':>8s} {'AUC-PR':>8s}")
for a in ARMS:
    print(f"{a:4s} {d[a].mean():8.4f} {d[a + '_aucpr'].mean():8.4f}")

rng = np.random.default_rng(0); n = len(d)
idx = rng.integers(0, n, (1000, n))
print("\n== Paired bootstrap over series (1000 draws): mean difference [95% CI] ==")
res = {}
for a, b in (("V1", "B0"), ("V2", "B0"), ("V3", "B0"), ("V4", "B0"), ("V3", "V4")):
    for m, suf in (("VUS-PR", ""), ("AUC-PR", "_aucpr")):
        df = (d[a + suf] - d[b + suf]).values
        ci = np.percentile(df[idx].mean(1), [2.5, 97.5])
        res[(a, b, m)] = (df.mean(), ci)
        print(f"{a}-{b} {m}: {df.mean():+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]  (wins {int((df > 0).sum())}, losses {int((df < 0).sum())})")

print("\n== Verdicts (VUS-PR) ==")
dv1 = res[("V1", "B0", "VUS-PR")][0]
print(f"P4a (|V1 - B0| < 0.01): diff {dv1:+.4f} ->", "HOLDS" if abs(dv1) < 0.01 else "FAILS")
dv3, ci3 = res[("V3", "B0", "VUS-PR")]
p4b = dv3 >= 0.01 and (ci3[0] > 0 or ci3[1] < 0)
print(f"P4b (V3 - B0 >= +0.01, CI excludes 0): diff {dv3:+.4f} [{ci3[0]:+.4f}, {ci3[1]:+.4f}] ->", "HOLDS" if p4b else "FAILS -> KILL (synthetic-only finding)")

print("\n== Descriptive ==")
print("series with MAD = 0 of the B0 point score:", int(d.mad0_B0.sum()), "| of the V2 point score:", int(d.mad0_V2.sum()))
d["src"] = d.file.str.split("_").str[1]
t = d.groupby("src")[ARMS].mean().round(3); t.insert(0, "n", d.groupby("src").size())
print(t.to_string())
print(f"\ndetector seconds total {d.det_seconds.sum():.0f}, total incl. metrics {d.seconds.sum():.0f} (sum over 2 workers)")
