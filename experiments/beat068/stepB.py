"""PREREG_BEAT068 step B: complementarity on Eval, per-series VUS-PR already on disk (no detector run)."""
import os, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
syn = pd.read_csv(os.path.join(HERE, "repo/benchmark_exp/leaderboard_results/Uni_Syntropic.csv")).set_index("file")["VUS-PR"]
ours = pd.read_csv(os.path.join(HERE, "../tsbad_kmean/per_series.csv")).set_index("file")
d = ours.join(syn.rename("SYN"), how="inner"); print("series:", len(d), "| Syntropic mean (repo CSV): %.4f" % d.SYN.mean())
for k in ("B0", "V2", "V3"):
    print(f"{k}: mean {d[k].mean():.4f} | ours higher on {(d[k] > d.SYN).sum()}/{len(d)} (by >0.05: {(d[k] > d.SYN + 0.05).sum()}) | "
          f"mean of per-series max(Syntropic, {k}) = {np.maximum(d[k], d.SYN).mean():.4f} (ceiling, not achievable)")
print("mean of per-series max(Syntropic, B0, V2) = %.4f (ceiling, not achievable)" % d[["SYN", "B0", "V2"]].max(1).mean())
# outside the prereg (descriptive only): CHARM per-series table from the same repo
ch = pd.read_csv(os.path.join(HERE, "repo/benchmark_exp/leaderboard_results/CHARM_uni_mergedTable_VUS-PR.csv"))
ch["file"] = ch["file"] + ".csv"; d = d.join(ch.set_index("file"), how="left")
print("[extra, not pre-registered] CHARM_kNN per-series table: n matched %d, mean %.4f; Syntropic higher on %d; V3 higher on %d"
      % (d.CHARM_kNN.notna().sum(), d.CHARM_kNN.mean(), (d.SYN > d.CHARM_kNN).sum(), (d.V3 > d.CHARM_kNN).sum()))
d["dom"] = [f.split("_")[1] for f in d.index]
print(d.groupby("dom")[["SYN", "B0", "V2", "V3", "CHARM_kNN"]].mean().round(3).assign(n=d.groupby("dom").size()).to_string())
