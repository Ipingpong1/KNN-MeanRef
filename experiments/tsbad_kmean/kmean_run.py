"""PREREG_TSBAD_KMEAN.md: B0 (= overnight arm U2, h5_protocol.unsup(kind="U2")) and variants V1-V4 on the TSB-AD-U Eval list.
Usage: python kmean_run.py <worker> <n_workers>. Resumable; writes results/part<worker>.jsonl (one line per file)."""
import json, os, sys, time, warnings
import numpy as np, pandas as pd, torch
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
H5 = os.path.join(os.path.dirname(os.path.dirname(HERE)), "overnight-dec9", "tsbad")
sys.path.insert(0, H5)
import h5_rockad as R  # noqa: E402  (windows, spread, MAXW, DATA: the overnight code itself)
from TSB_AD.utils.slidingWindows import find_length_rank  # noqa: E402
from TSB_AD.evaluation.basic_metrics import basic_metricor, generate_curve  # noqa: E402
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2)))
K0, KM = 5, 10            # B0: mean distance to the 5 nearest (overnight U2); V1/V2: mean of the 10 nearest windows


def mm(p):
    return (p - p.min()) / (p.max() - p.min() + 1e-12)


def rz(s):
    med = np.median(s)
    return (s - med) / (1.4826 * np.median(np.abs(s - med)) + 1e-12)


def fill(s):               # same NaN rule as R.knn_score
    return np.where(np.isnan(s), np.nanmax(s) if np.isfinite(np.nanmax(s)) else 0.0, s)


def window_scores(W, st, w):
    """One pass over the neighbours. Exclusion zone as in U2: training windows whose start is within w of the query's.
    Returns window scores (B0, V1, V2)."""
    A = torch.tensor(W, dtype=torch.float32); stt = torch.tensor(st)
    b0, v1, v2 = [], [], []
    for i in range(0, len(A), 4096):
        B = A[i:i + 4096]
        d = torch.cdist(B, A)
        near = (stt[i:i + 4096][:, None] - stt[None, :]).abs() < w
        d = d.masked_fill(near, float("inf"))
        v, idx = d.topk(min(KM, A.shape[0]), largest=False)
        # B0: identical to R.knn_score(F, F, 5, st, st, w) (the 5 smallest of the 10 smallest are the 5 smallest)
        v5 = v[:, :min(K0, A.shape[0])]
        v5 = torch.where(torch.isinf(v5), torch.nan, v5)
        b0.append(torch.nanmean(v5, 1))
        # V1 / V2: reference = mean of the (up to) 10 nearest non-trivial neighbour windows
        ok = torch.isfinite(v).float()                                    # [n, k] neighbours outside the exclusion zone
        ref = (A[idx] * ok[:, :, None]).sum(1) / ok.sum(1, keepdim=True).clamp(min=1)
        res = B - ref
        none = ok.sum(1) == 0
        s1 = res.norm(dim=1); s2 = res.abs().max(1).values
        s1[none] = torch.nan; s2[none] = torch.nan
        v1.append(s1); v2.append(s2)
    return [fill(torch.cat(a).numpy().astype(float)) for a in (b0, v1, v2)]


def run_file(fn):
    df = pd.read_csv(os.path.join(R.DATA, fn)).dropna()
    x = df["Data"].values.astype(float); y = df["Label"].values.astype(int)
    sw = find_length_rank(x.reshape(-1, 1), rank=1)
    xs = mm(x); w = max(int(sw), 8)
    stride = max(1, int(np.ceil((len(xs) - w + 1) / R.MAXW)))
    st, W = R.windows(xs, w, stride)
    t = time.time()
    sB0, sV1, sV2 = window_scores(W, st, w)
    P = {k: mm(R.spread(st, s, w, len(xs))) for k, s in (("B0", sB0), ("V1", sV1), ("V2", sV2))}
    zB0 = rz(P["B0"])
    P["V3"] = mm(np.maximum(zB0, rz(P["V2"])))
    med = np.median(x); dev = np.abs(x - med) / (np.median(np.abs(x - med)) + 1e-12)
    P["V4"] = mm(np.maximum(zB0, rz(dev)))
    r = dict(file=fn, n=len(x), w=int(w), stride=int(stride), det_seconds=time.time() - t,
             mad0_B0=bool(np.median(np.abs(P["B0"] - np.median(P["B0"]))) == 0),
             mad0_V2=bool(np.median(np.abs(P["V2"] - np.median(P["V2"]))) == 0))
    g = basic_metricor()
    for k, p in P.items():      # the two calls get_metrics makes for these two metrics, with its defaults
        r[k] = float(generate_curve(y.astype(int), p, sw, "opt", 250)[-1])
        r[k + "_aucpr"] = float(g.metric_PR(y, p))
    return r


if __name__ == "__main__":
    wk, nw = int(sys.argv[1]), int(sys.argv[2])
    files = list(pd.read_csv(os.path.join(H5, "TSB-AD-U-Eva.csv"))["file_name"])
    if len(sys.argv) > 3:
        files = files[:int(sys.argv[3])]
    outp = os.path.join(HERE, "results", f"part{wk}.jsonl"); os.makedirs(os.path.dirname(outp), exist_ok=True)
    done = {json.loads(l)["file"] for l in open(outp)} if os.path.exists(outp) else set()
    for j, fn in enumerate(files):
        if j % nw != wk or fn in done:
            continue
        t = time.time()
        try:
            r = run_file(fn)
        except Exception as e:
            print(fn, "FAILED", type(e).__name__, e, flush=True); continue
        r["seconds"] = time.time() - t
        with open(outp, "a") as f:
            f.write(json.dumps(r) + "\n")
        print(j, fn, round(r["seconds"], 1), {k: round(r[k], 3) for k in ("B0", "V1", "V2", "V3", "V4")}, flush=True)
