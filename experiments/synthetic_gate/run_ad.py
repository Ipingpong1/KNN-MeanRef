"""Generate gate data (fixed seeds) and run detectors. Point scores [N, N_TE] -> series score = max, saved to out/<det>.npy.
Usage: python run_ad.py gen | python run_ad.py <det>   det in: sdiff, subknn_np, ideal, minirocket_knn, tsbad_subknn, tsbad_subpca, tsbad_iforest, tspulse"""
import os, sys, time, numpy as np
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(v, "4")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from ad_core import *

AMPS = {"spike": (1.35, 1.65), "level": (0.155, 0.19), "variance": (1.24, 1.36), "shape": (0.135, 0.18)}
NPER = int(os.environ.get("NPER", 200))
OUT = os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)

def gen_all():
    X, M, lab, amp, loc = [], [], [], [], []
    k = 0
    for typ in TYPES:
        for a in AMPS[typ]:
            x, m, l = gen(typ, a, NPER, np.random.default_rng(3000 + k)); k += 1
            X.append(x); M.append(m); lab += [typ]*NPER; amp += [a]*NPER; loc.append(l)
    for j in range(2):
        x, m, l = gen("none", 0, NPER, np.random.default_rng(4000 + j))
        X.append(x); M.append(m); lab += ["none"]*NPER; amp += [float(j)]*NPER; loc.append(l)
    np.savez(os.path.join(OUT, "data.npz"), X=np.concatenate(X), M=np.concatenate(M), typ=np.array(lab),
             amp=np.array(amp, float), loc=np.concatenate(loc))

def load():
    d = np.load(os.path.join(OUT, "data.npz")); return d["X"], d["M"], d["typ"], d["amp"]

# ---- detectors: X [N,T] (train prefix = X[:, :N_TR], test = X[:, N_TR:]) -> point scores [N, N_TE], higher = more anomalous.
# Every detector may fit only on the clean train prefix of the SAME series (unsupervised, per series), as in H5.
def run_sdiff(X): return det_seasonal_diff(X)
def run_subknn_np(X): return det_subknn(X)

def run_minirocket_knn(X):
    # H5 arm mr2000_k20 (PREREG_OVERNIGHT addendum 1; chosen on the TSB-AD-U Tuning list), using the H5 functions
    # themselves from overnight-dec9/tsbad/h5_rockad.py: MinMax-scaled series, window = find_length_rank(rank=1),
    # stride from MAXW, aeon MiniRocket(2000 kernels, seed 0) fit on the train-prefix windows, features z-scored by
    # train statistics, mean distance to the 20 nearest train windows, window scores spread to points by averaging.
    # Only difference from H5's run_file: the final per-series MinMax of the point scores is dropped (it would set
    # every series' maximum to 1 and erase the series-level score); only windows overlapping the test segment are
    # scored (test-point scores are identical, it just skips the kNN for train-only windows).
    import warnings; warnings.filterwarnings("ignore")
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "overnight-dec9", "tsbad"))
    import h5_rockad as R
    from aeon.transformations.collection.convolution_based import MiniRocket
    out = np.empty((len(X), N_TE))
    for i, x in enumerate(X):
        sw = R.find_length_rank(x.reshape(-1, 1), rank=1)
        xs = (x - x.min()) / (x.max() - x.min() + 1e-12)
        w = max(int(sw), 8)
        stride = max(1, int(np.ceil((len(xs) - w + 1) / R.MAXW)))
        st, W = R.windows(xs, w, stride)
        trm = st + w <= N_TR
        wf = W if w >= 9 else np.pad(W, ((0, 0), (0, 9 - w)), mode="edge")
        tr = MiniRocket(n_kernels=2000, random_state=0, n_jobs=1).fit(wf[trm][:, None, :])
        Fm = np.concatenate([tr.transform(wf[j:j + 5000][:, None, :]) for j in range(0, len(wf), 5000)])
        mu, sd = Fm[trm].mean(0), Fm[trm].std(0) + 1e-6
        F = (Fm - mu) / sd
        te = st + w > N_TR                                   # windows that touch the test segment
        s = R.knn_score(F[trm], F[te], 20)
        acc = np.zeros(T); cnt = np.zeros(T)                 # same averaging as R.spread, restricted to these windows
        for a_, v in zip(st[te], s):
            acc[a_:a_ + w] += v; cnt[a_:a_ + w] += 1
        out[i] = (acc[N_TR:] / np.maximum(cnt[N_TR:], 1))
    return out

def _tsbad_full_series(X, name, hp):
    # Sub_KNN, Sub_PCA and IForest are in TSB-AD's Unsupervise_AD_Pool (no fit-on-prefix API), so each is run with
    # run_Unsupervise_AD on the full 3000 points and the last 1000 scores are kept. HP = Optimal_Uni_algo_HP_dict
    # (TSB_AD/HP_list.py). No MinMax of the scores (TSB-AD applies it only before its metrics).
    import warnings; warnings.filterwarnings("ignore")
    from TSB_AD.model_wrapper import run_Unsupervise_AD
    out = np.empty((len(X), N_TE))
    for i, x in enumerate(X):
        s = run_Unsupervise_AD(name, x.reshape(-1, 1), **hp)
        if isinstance(s, str):
            raise RuntimeError(f"{name} failed on series {i}: {s}")
        s = np.asarray(s, float).ravel(); assert len(s) == T, len(s)
        out[i] = s[N_TR:]
    return out

def run_tsbad_subknn(X):
    return _tsbad_full_series(X, "Sub_KNN", {"periodicity": 2, "n_neighbors": 50})      # rank-2 period: window ~100 here
def run_tsbad_subpca(X):
    return _tsbad_full_series(X, "Sub_PCA", {"periodicity": 1, "n_components": None})   # rank-1 period: window ~50
def run_tsbad_iforest(X):
    return _tsbad_full_series(X, "IForest", {"n_estimators": 200})                      # wrapper default slidingWindow=100

def run_tspulse(X):
    # TSPulse zero-shot exactly as TSB-AD's run_TSPulse_ZS / TSPulsePipeline (repo main, TSB_AD/models/TSPulse.py) with
    # Optimal_Uni_algo_HP_dict['TSPulse_ZS'] = {win_size: 96, prediction_mode: 'time'}: same from_pretrained arguments
    # and the same TimeSeriesAnomalyDetectionPipeline arguments, scored on the full 3000-point series, last 1000 kept.
    # Only difference: the per-series MinMax inside TSPulseADUtility.adjust_boundary and TSB-AD's final division by the
    # series maximum are removed (identity scaler), because they set every series' maximum to 1 and erase the
    # series-level score. Inputs are still standardised per series by the pipeline, so scores are comparable.
    import warnings; warnings.filterwarnings("ignore")
    import pandas as pd, torch
    torch.set_num_threads(4)
    import tsfm_public.models.tspulse.utils.ad_helpers as H
    from tsfm_public.models.tspulse.modeling_tspulse import TSPulseForReconstruction
    from tsfm_public.toolkit.time_series_anomaly_detection_pipeline import TimeSeriesAnomalyDetectionPipeline
    class _Identity:
        def fit_transform(self, a): return np.asarray(a, float)
    H.MinMaxScaler_ = _Identity
    model = TSPulseForReconstruction.from_pretrained(
        "ibm-granite/granite-timeseries-tspulse-r1", num_input_channels=1, decoder_mode="common_channel",
        scaling="revin", mask_type="user")
    scorer = TimeSeriesAnomalyDetectionPipeline(
        model, target_columns=["x1"], prediction_mode=["time"], aggregation_length=96, smoothing_window=8,
        least_significant_scale=0.0, least_significant_score=1.0,
        device="cuda" if torch.cuda.is_available() else "cpu")
    out = np.empty((len(X), N_TE))
    for i, x in enumerate(X):
        df = pd.DataFrame(x.reshape(-1, 1), columns=["x1"])
        df["timestamp"] = pd.date_range("2002-01-01", freq="5s", periods=len(df))
        sc = scorer(df, batch_size=256)["anomaly_score"].values.ravel(); assert len(sc) == T, len(sc)
        out[i] = sc[N_TR:]
        if i % 100 == 0: print("tspulse", i, flush=True)
    return out

RUN = {k[4:]: v for k, v in globals().items() if k.startswith("run_")}

if __name__ == "__main__":
    if sys.argv[1] == "gen":
        gen_all(); print("gen done"); sys.exit()
    X, M, typ, amp = load()
    if sys.argv[1] in ("ideal", "plugin"):
        if sys.argv[1] == "plugin":   # background estimated from the train prefix only (LS fit, known period P)
            tr = np.arange(N_TR); Z = np.stack([np.sin(2*np.pi*tr/P), np.cos(2*np.pi*tr/P), np.ones(N_TR)], 1)
            coef = np.linalg.lstsq(Z, X[:, :N_TR].T, rcond=None)[0]
            Zf = np.stack([np.sin(2*np.pi*tt/P), np.cos(2*np.pi*tt/P), np.ones(T)], 1)
            M = (Zf @ coef).T
        s = np.empty(len(X))
        for t_ in set(typ):
            if t_ == "none":
                continue
            for a in set(amp[typ == t_]):
                idx = np.where((typ == t_) & (amp == a))[0]; n_ = np.where(typ == "none")[0]
                st = ideal_stat(t_, np.concatenate([X[idx], X[n_]]), np.concatenate([M[idx], M[n_]]), a)
                np.save(os.path.join(OUT, f"{sys.argv[1]}_{t_}_{a}.npy"), st)
        print(sys.argv[1], "done"); sys.exit()
    t0 = time.time(); ps = RUN[sys.argv[1]](X)
    assert ps.shape == (len(X), N_TE), ps.shape
    ps = np.nan_to_num(np.asarray(ps, float), nan=0.0)
    np.save(os.path.join(OUT, sys.argv[1] + ".npy"), ps.max(1))
    print(sys.argv[1], "done", f"{time.time()-t0:.0f}s")
