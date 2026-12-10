"""PREREG_BEAT068 step D. Candidate = Syntropic fused score + w_B * robust_z(B0) + w_V * robust_z(V2),
robust z = TSB_AD.models.Syntropic._normalise (nan_to_num, then (s - median) / (IQR + 1e-8)).
VUS-PR = generate_curve(y, score, sw, "opt", 250)[-1], sw = find_length_rank of the repo (as Run_Detector_U.py).
Usage: PYTHONPATH=repo python d_fuse.py tune   -> out/D_tuning_table.csv + out/D_PICK.json (timestamped)
       PYTHONPATH=repo python d_fuse.py eval   -> requires D_PICK.json; one Eval pass with the pick; out/D_eval_per_series.csv"""
import json, os, sys, time, datetime, itertools, warnings
import numpy as np, pandas as pd
from multiprocessing import Pool
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(os.path.dirname(HERE)), "overnight-dec9", "tsbad", "data", "TSB-AD-U")
from TSB_AD.models.Syntropic import _normalise
from TSB_AD.utils.slidingWindows import find_length_rank
from TSB_AD.evaluation.basic_metrics import generate_curve
GRID = [0, 0.5, 1, 2]; COMBOS = list(itertools.product(GRID, GRID))
LIST = {"eval": "TSB-AD-U-Eva.csv", "tune": "TSB-AD-U-Tuning.csv"}
OUT = os.path.join(HERE, "out")

def load(split, fn):
    df = pd.read_csv(os.path.join(DATA, fn)).dropna()
    y = df["Label"].astype(int).to_numpy(); sw = find_length_rank(df.iloc[:, 0].values.astype(float).reshape(-1, 1), rank=1)
    syn = np.load(os.path.join(OUT, f"syn_{split}", fn[:-4] + ".npz"))["s"]
    o = np.load(os.path.join(OUT, f"ours_{split}", fn[:-4] + ".npz"))
    assert len(syn) == len(y) == len(o["B0"]) == len(o["V2"]), fn
    return y, sw, syn, _normalise(o["B0"]), _normalise(o["V2"])

def vus(y, s, sw):
    return float(generate_curve(y, s, sw, "opt", 250)[-1])

def job(a):
    split, fn, combos = a
    y, sw, syn, zb, zv = load(split, fn)
    return fn, [vus(y, syn + wb * zb + wv * zv, sw) for wb, wv in combos]

if __name__ == "__main__":
    split = sys.argv[1]
    files = list(pd.read_csv(os.path.join(HERE, "repo", "Datasets", "File_List", LIST[split]))["file_name"])
    pickp = os.path.join(OUT, "D_PICK.json")
    if split == "tune":
        assert not os.path.exists(pickp), "pick already recorded"
        with Pool(4) as p:
            res = p.map(job, [("tune", fn, COMBOS) for fn in files], chunksize=1)
        M = np.array([r[1] for r in res])                                   # [48, 16]
        pd.DataFrame(M, index=[r[0] for r in res], columns=[f"wB{b}_wV{v}" for b, v in COMBOS]).to_csv(os.path.join(OUT, "D_tuning_per_series.csv"))
        tab = pd.DataFrame(dict(w_B=[c[0] for c in COMBOS], w_V=[c[1] for c in COMBOS], tuning_vus_pr=M.mean(0)))
        tab["total_w"] = tab.w_B + tab.w_V
        best = tab.sort_values(["tuning_vus_pr", "total_w"], ascending=[False, True], kind="stable").iloc[0]
        tab.to_csv(os.path.join(OUT, "D_tuning_table.csv"), index=False); print(tab.to_string(index=False))
        pick = dict(w_B=float(best.w_B), w_V=float(best.w_V), tuning_vus_pr=float(best.tuning_vus_pr), n_tuning=len(files),
                    recorded=datetime.datetime.now().astimezone().isoformat(), table=tab.to_dict("records"))
        json.dump(pick, open(pickp, "w"), indent=1); print("PICK", pick["w_B"], pick["w_V"], pick["recorded"])
    else:
        pick = json.load(open(pickp)); combo = (pick["w_B"], pick["w_V"])
        outp = os.path.join(OUT, "D_eval_per_series.csv"); assert not os.path.exists(outp), "Eval already run once"
        with Pool(4) as p:
            res = p.map(job, [("eval", fn, [(0, 0), combo]) for fn in files], chunksize=1)
        d = pd.DataFrame([(r[0], r[1][0], r[1][1]) for r in res], columns=["file", "syntropic", "candidate"])
        d.to_csv(outp, index=False)
        diff = (d.candidate - d.syntropic).values; rng = np.random.default_rng(680)
        bs = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(1000)]); lo, hi = np.percentile(bs, [2.5, 97.5])
        c = d.candidate.mean()
        print(f"pick w_B={combo[0]} w_V={combo[1]} | n={len(d)} | Syntropic (our run) {d.syntropic.mean():.4f} | candidate {c:.4f} | "
              f"diff {diff.mean():+.4f} CI [{lo:+.4f},{hi:+.4f}] | candidate higher on {(diff > 0).sum()}, lower on {(diff < 0).sum()}")
        if combo == (0, 0) or not lo > 0: v = "FAILS"
        elif c >= 0.685: v = "BEATS"
        elif c >= 0.670: v = "MATCHES"
        else: v = "FAILS"
        print("VERDICT:", v)
