"""PREREG_BEAT068 step A: our Syntropic run vs the repo's Uni_Syntropic.csv."""
import glob, json, os, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
r = pd.DataFrame([json.loads(l) for f in sorted(glob.glob(os.path.join(HERE, "out/syn_eval_part*.jsonl"))) for l in open(f)])
dup = r[r.duplicated("file", keep=False)]
print("duplicate rows (smoke-test files rerun by worker 1):", len(dup), "| max VUS-PR spread within duplicates: %.2e" % (dup.groupby("file").vus_pr.agg(lambda v: v.max() - v.min()).max() if len(dup) else 0))
r = r.drop_duplicates("file").set_index("file")
pub = pd.read_csv(os.path.join(HERE, "repo/benchmark_exp/leaderboard_results/Uni_Syntropic.csv")).set_index("file")
d = r.join(pub, how="outer"); print("ours n:", len(r), "| published n:", len(pub), "| joined, both present:", int((d.vus_pr.notna() & d["VUS-PR"].notna()).sum()))
dv = (d.vus_pr - d["VUS-PR"]).abs(); da = (d.auc_pr - d["AUC-PR"]).abs()
print("mean VUS-PR ours %.4f | published CSV %.4f | prereg target 0.6692 | abs diff of means %.4f" % (d.vus_pr.mean(), d["VUS-PR"].mean(), abs(d.vus_pr.mean() - 0.6692)))
print("per-series |diff| VUS-PR: max %.6f, mean %.6f, n > 0.001: %d, n > 0.01: %d" % (dv.max(), dv.mean(), (dv > 1e-3).sum(), (dv > 1e-2).sum()))
print("per-series |diff| AUC-PR: max %.6f, n > 0.01: %d" % (da.max(), (da > 1e-2).sum()))
print("largest VUS-PR differences:"); print(d.assign(absdiff=dv).sort_values("absdiff", ascending=False)[["n", "vus_pr", "VUS-PR", "absdiff"]].head(8).to_string())
print("detector seconds: total %.0f (%.1f min), max %.0f | published Time column total %.0f" % (r.det_seconds.sum(), r.det_seconds.sum()/60, r.det_seconds.max(), pub.Time.sum()))
ok = abs(d.vus_pr.mean() - 0.6692) <= 0.005 and len(r) == 350
print("STEP A:", "PASS" if ok else "FAIL", "(mean within 0.005 of 0.6692; per-series max abs diff reported above)")
