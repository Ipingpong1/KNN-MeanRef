"""PREREG_F5_F6.md, F6: mean VUS-PR of official Sub_PCA / Sub_KNN through our pipeline vs published; pass = within 0.03."""
import json, glob, os, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
H5 = os.path.join(os.path.dirname(os.path.dirname(HERE)), "overnight-dec9", "tsbad")
rows = {}
for f in sorted(glob.glob(os.path.join(HERE, "results", "f6_part*.jsonl"))):
    for l in open(f):
        r = json.loads(l); rows[r["file"]] = r
files = list(pd.read_csv(os.path.join(H5, "TSB-AD-U-Eva.csv"))["file_name"])
d = pd.DataFrame([rows[f] for f in files if f in rows]); d.to_csv(os.path.join(HERE, "f6_per_series.csv"), index=False)
pub = pd.read_csv(os.path.join(H5, "published", "uni_mergedTable_VUS-PR.csv")).set_index("file")
print(f"series: {len(d)} of {len(files)}")
allok = True
for name, col, lead in (("Sub_PCA", "Sub-PCA", 0.42), ("Sub_KNN", "Sub-KNN", 0.35)):
    v = pd.to_numeric(d[name], errors="coerce"); nfail = int(v.isna().sum())
    m_present = v.mean(); m_zero = v.fillna(0).mean()          # the official script writes 0 for a failed run
    p = d.file.map(pub[col]); both = v.notna() & p.notna()
    ok = abs(m_zero - lead) <= 0.03; allok &= ok
    print(f"{name}: mean VUS-PR {m_zero:.4f} (failed runs as 0, as the official script does; {nfail} failed; mean over successful runs {m_present:.4f}) | "
          f"AUC-PR {pd.to_numeric(d[name + '_aucpr'], errors='coerce').mean():.4f} | published leaderboard {lead:.2f} | diff {m_zero - lead:+.4f} -> {'PASS' if ok else 'FAIL'}")
    print(f"    per-file published table (uni_mergedTable_VUS-PR.csv), {int(both.sum())} files in both: published mean {p[both].mean():.4f}, ours {v[both].mean():.4f}, "
          f"max |diff| {(v[both] - p[both]).abs().max():.2e}, files with |diff| > 0.01: {int(((v[both] - p[both]).abs() > 0.01).sum())}")
    print(f"    detector+metric seconds: {d[name + '_seconds'].sum():.0f}")
print("F6:", "PASS" if allok else "FAIL")
