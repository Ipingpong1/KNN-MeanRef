"""PREREG_BEAT068 step C adapter: Syntropic and its components on the synthetic gate grid (../out/data.npz).
Usage: PYTHONPATH=repo python run_ad_syn.py <syn_wsk|syn_diffz|syn_wsk_diffz|syntropic>
As ../run_ad.py: each series x [3000], data_train = x[:2000] (clean prefix), point scores on the full series, the last
1000 kept, series score = max, saved to ../out/<name>.npy. Functions are the TSB-AD repo's TSB_AD/models/Syntropic.py,
unchanged, with Optimal_Uni_algo_HP_dict['Syntropic'] (k=3, max_train_windows=20000, weights 2:1:0.5, device cpu).
  syn_wsk       = wsk(x, 2000)            (its own per-scale robust z, max over scales)
  syn_diffz     = diffz(x, 2000)
  syn_wsk_diffz = weighted mean of robust_z(wsk), robust_z(diffz), weights 2:1 (Syntropic's fusion line without Time-RCD)
  syntropic     = run_Syntropic_Semisupervised(x[:2000], x, **HP)   (with Time-RCD zero-shot, CPU)
No normalisation is added or removed: Syntropic's robust z (median/IQR over the series) is not a MinMax, so the
series maximum stays informative."""
import os, sys, time, warnings, numpy as np
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); UP = os.path.dirname(HERE); sys.path.insert(0, UP)
from ad_core import N_TR, N_TE, T
import torch; torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4))); torch.manual_seed(2024); np.random.seed(2024)
from TSB_AD.models import Syntropic as S
from TSB_AD.HP_list import Optimal_Uni_algo_HP_dict
HP = Optimal_Uni_algo_HP_dict["Syntropic"]

def one(name, x):
    if name == "syn_wsk":
        return S.wsk(x, N_TR, k=HP["k"], max_train_windows=HP["max_train_windows"])
    if name == "syn_diffz":
        return S.diffz(x, N_TR)
    if name == "syn_wsk_diffz":
        parts = [S.wsk(x, N_TR, k=HP["k"], max_train_windows=HP["max_train_windows"]), S.diffz(x, N_TR)]
        return np.average([S._normalise(p) for p in parts], axis=0, weights=np.asarray(HP["weights"][:2], float))
    if name == "syntropic":
        return S.run_Syntropic_Semisupervised(x[:N_TR].reshape(-1, 1), x.reshape(-1, 1), **HP).ravel()
    raise KeyError(name)

if __name__ == "__main__":
    name = sys.argv[1]; X = np.load(os.path.join(UP, "out", "data.npz"))["X"]
    t0 = time.time(); out = np.empty((len(X), N_TE))
    for i, x in enumerate(X):
        s = np.asarray(one(name, x), float).ravel(); assert len(s) == T, len(s)
        out[i] = s[N_TR:]
        if i % 200 == 0: print(name, i, f"{time.time()-t0:.0f}s", flush=True)
    out = np.nan_to_num(out, nan=0.0)
    np.save(os.path.join(UP, "out", name + ".npy"), out.max(1)); print(name, "done", f"{time.time()-t0:.0f}s")
