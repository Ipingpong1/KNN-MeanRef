"""PREREG_BEAT068 step D input: B0 and V2 point scores (tsbad_kmean/kmean_run.py's functions, unchanged) for the
Tuning and Eval lists. The body of one() is kmean_run.run_file up to its P dict (run_file itself does not return the
point scores). Run in the overnight env WITHOUT the new repo on PYTHONPATH, as kmean_run was.
Usage: python d_scores.py <eval|tune>   -> out/ours_<split>/<file>.npz (B0, V2), resumable."""
import os, sys, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tsbad_kmean"))
import kmean_run as K
R = K.R
LIST = {"eval": "TSB-AD-U-Eva.csv", "tune": "TSB-AD-U-Tuning.csv"}

def one(fn):
    df = pd.read_csv(os.path.join(R.DATA, fn)).dropna()
    x = df["Data"].values.astype(float)
    sw = K.find_length_rank(x.reshape(-1, 1), rank=1)
    xs = K.mm(x); w = max(int(sw), 8)
    stride = max(1, int(np.ceil((len(xs) - w + 1) / R.MAXW)))
    st, W = R.windows(xs, w, stride)
    sB0, sV1, sV2 = K.window_scores(W, st, w)
    P = {k: K.mm(R.spread(st, s, w, len(xs))) for k, s in (("B0", sB0), ("V2", sV2))}
    return P, int(sw)

if __name__ == "__main__":
    split = sys.argv[1]
    files = list(pd.read_csv(os.path.join(K.H5, LIST[split]))["file_name"])
    d = os.path.join(HERE, "out", f"ours_{split}"); os.makedirs(d, exist_ok=True)
    for j, fn in enumerate(files):
        p = os.path.join(d, fn[:-4] + ".npz")
        if os.path.exists(p): continue
        P, sw = one(fn)
        np.savez_compressed(p[:-4] + ".tmp.npz", B0=P["B0"], V2=P["V2"], sw_old=sw); os.replace(p[:-4] + ".tmp.npz", p)
        print(j, fn, flush=True)
    print("done", split)
