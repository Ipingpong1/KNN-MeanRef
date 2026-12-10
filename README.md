# KNN-MeanRef

A fully unsupervised time-series anomaly detector built from plain raw-window kNN plus one change suggested by
detection theory, and the experiments behind it.

**TSB-AD-U (350 eval series), official `get_metrics`, TSB-AD `main` 303dffb: VUS-PR 0.6410** (AUC-PR 0.5888,
VUS-ROC 0.8848, AUC-ROC 0.8662, Affiliation-F 0.9255). No training prefix, no pretrained model, one global config,
deterministic, ~4.5 min CPU for all 350 series.

For context (community leaderboard, Oct 20 2026): CHARM (kNN) 0.68, Syntropic 0.67, CHARM (ZS) 0.61, VERITY-AD 0.61.
Both leaders use the training prefix and learned or pretrained components. Not submitted to the leaderboard yet.

## The detector
The series is min-max scaled and cut into windows of one period (`find_length_rank`, rank 1, at least 8 points).
Neighbours exclude trivial matches (windows starting fewer than p points away). Two window scores:
- **D**: mean distance to the 5 nearest non-trivial windows (plain raw-window kNN).
- **R**: largest absolute pointwise residual between the window and the **mean** of its 10 nearest non-trivial windows.

Each is spread to points, min-max scaled and robust-z normalised (median/MAD); the point score is max(z(D), z(R)).
Code: [`code/KNN_MeanRef.py`](code/KNN_MeanRef.py) (drops into `TSB_AD/models/`); the full TSB-AD patch is in
[`code/tsbad_patch/`](code/tsbad_patch/); per-series results in [`results/Uni_KNN_MeanRef.csv`](results/Uni_KNN_MeanRef.csv).

## Why R: the idea behind it
Comparing a test window with its single nearest clean window subtracts a reference that carries its own noise, so the
residual noise doubles and, for point-like anomalies, half the evidence is lost: an efficiency ceiling of about 0.5
relative to the optimal (likelihood-ratio) detector. Averaging the k nearest windows shrinks the reference noise, so the
ceiling rises to k/(k+1). On synthetic data (sine + noise, planted anomalies, ideal detector computable):
1-NN max-residual efficiency on spikes 0.58, mean-of-10 reference 0.87 (theory 0.91). Both predictions were
pre-registered. See [`docs/RESULTS_AD.md`](docs/RESULTS_AD.md).

## Results on TSB-AD-U (pip-release estimator; see the scoring note)
| Arm | VUS-PR |
|---|---|
| D alone (raw kNN) | 0.6255 |
| distance to mean of 10 neighbours (predicted: no gain) | 0.6267 |
| R alone | 0.6501 |
| **D + R (KNN-MeanRef)** | **0.6566** (0.6410 on TSB-AD `main`) |
| D + PAI-style point deviation | 0.6235 |
- Paired gain of D+R over D: +0.031 [+0.016, +0.048]; pre-registered before scoring.
- Mechanism check (pre-registered): the gain sits on short anomalies (<= 3 points: +0.13; longer than the window: -0.01),
  mostly from YAHOO.
- Our evaluation reproduces published Sub-PCA (0.4235 vs 0.42) and Sub-KNN (0.3499 vs 0.35).
- A fresh-clone rerun of the unmodified `Run_Detector_U.py` reproduces the CSV exactly.
Details: [`docs/RESULTS_TSBAD.md`](docs/RESULTS_TSBAD.md).

## Honest caveats
- Not an untouched-test result. k = 5 for D was chosen (weakly) on the 48 Tuning series; the trivial-match exclusion and
  dropping the training prefix were decided after seeing eval results of an earlier version; R was designed after D's
  eval score was known (but pre-registered as the primary candidate before scoring).
- On the 48 Tuning series D+R is not distinguishable from D (0.598 vs 0.593).
- Scoring version: TSB-AD's `find_length_rank` differs between the pip release and `main` on 27 of 350 series
  (0.6566 vs 0.6410).
- Fusing it with Syntropic did not help (pre-registered attempt failed on the Tuning list) even though the two win on
  different series; and efficiency on our synthetic grid did not predict real leaderboard ranking.
See [`docs/RESULTS_BEAT068.md`](docs/RESULTS_BEAT068.md) and [`docs/LITCHECK_AD.md`](docs/LITCHECK_AD.md).

## Repository layout
- `code/`: detector and TSB-AD patch.
- `results/`: per-series leaderboard CSV (and Tuning results).
- `experiments/synthetic_gate/`: synthetic anomaly generator, ideal (GLRT) detectors, efficiency gate.
- `experiments/synthetic_followups/`: threshold efficiency, z-normalisation cost, kNN noise-ceiling test.
- `experiments/tsbad_kmean/`: the TSB-AD-U runs (D, R, fusions), mechanism and validity checks.
- `experiments/beat068/`: Syntropic reproduction and the failed fusion attempt.
- `experiments/leaderboard/`: submission requirements and reproduction comparison.
- `docs/`: pre-registrations are next to their code; results, literature check, draft leaderboard PR text.

## Reproduce (leaderboard number)
```bash
git clone https://github.com/TheDatumOrg/TSB-AD.git && cd TSB-AD && git checkout 303dffb
git am /path/to/KNN-Meanref/code/tsbad_patch/*.patch
pip install -r requirements.txt && pip install -e .
# put the TSB-AD-U csv files in Datasets/TSB-AD-U/
cd benchmark_exp && mkdir -p eval/metrics/uni
python Run_Detector_U.py --AD_Name KNN_MeanRef --save True
```

License: Apache-2.0.
