"""PREREG_F5_F6.md, F6: TSB-AD's own Sub_PCA and Sub_KNN (Optimal_Uni_algo_HP_dict) through the official run path
(benchmark_exp/Run_Detector_U.py: load, find_length_rank rank 1, run_Unsupervise_AD, MinMax) and the F4 metric call.
Usage: python f6_run.py <worker> <n_workers>. Resumable; results/f6_part<worker>.jsonl."""
import json, os, sys, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
H5 = os.path.join(os.path.dirname(os.path.dirname(HERE)), "overnight-dec9", "tsbad")
DATA = os.path.join(H5, "data", "TSB-AD-U")
from sklearn.preprocessing import MinMaxScaler
from TSB_AD.model_wrapper import run_Unsupervise_AD
from TSB_AD.HP_list import Optimal_Uni_algo_HP_dict
from TSB_AD.utils.slidingWindows import find_length_rank
from TSB_AD.evaluation.basic_metrics import basic_metricor, generate_curve

wk, nw = int(sys.argv[1]), int(sys.argv[2])
files = list(pd.read_csv(os.path.join(H5, "TSB-AD-U-Eva.csv"))["file_name"])
outp = os.path.join(HERE, "results", f"f6_part{wk}.jsonl")
done = {json.loads(l)["file"] for l in open(outp)} if os.path.exists(outp) else set()
for j, fn in enumerate(files):
    if j % nw != wk or fn in done:
        continue
    df = pd.read_csv(os.path.join(DATA, fn)).dropna()
    data = df.iloc[:, 0:-1].values.astype(float); label = df["Label"].astype(int).to_numpy()
    sw = find_length_rank(data[:, 0].reshape(-1, 1), rank=1)
    r = dict(file=fn, n=len(label), sw=int(sw)); g = basic_metricor()
    for name in ("Sub_PCA", "Sub_KNN"):
        t = time.time()
        out = run_Unsupervise_AD(name, data, **Optimal_Uni_algo_HP_dict[name])
        if isinstance(out, np.ndarray):
            out = MinMaxScaler(feature_range=(0, 1)).fit_transform(out.reshape(-1, 1)).ravel()
            r[name] = float(generate_curve(label.astype(int), out, sw, "opt", 250)[-1])
            r[name + "_aucpr"] = float(g.metric_PR(label, out))
        else:
            r[name] = None; r[name + "_err"] = str(out)[:200]
        r[name + "_seconds"] = time.time() - t
    with open(outp, "a") as f:
        f.write(json.dumps(r) + "\n")
    print(j, fn, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k not in ("file",)}, flush=True)
