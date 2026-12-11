<!-- claude-projects-attribution: {"github_login":"Ipingpong1"} -->
_Requested by **Matias** · [project thread](https://claude.ai/code/project/chan_01G8dC9nWQahqyZpcewYdPpS?thread=cmsg_01G8dC9nWQahqyZpcewYdPpS4Z3JL4shZsypsqHrqniAc9)_

# Add KNN_MeanRef (TSB-AD-U)

Adds `KNN_MeanRef`, a univariate, fully unsupervised detector, with its per-series results in
`benchmark_exp/leaderboard_results/Uni_KNN_MeanRef.csv`. It uses no training prefix and no pretrained model.

**TSB-AD-U eval (350 series), official `get_metrics`, current `main` (303dffb):**

| VUS-PR | AUC-PR | VUS-ROC | AUC-ROC | Affiliation-F |
|---|---|---|---|---|
| 0.6410 | 0.5888 | 0.8848 | 0.8662 | 0.9255 |

## Method

The series is min-max scaled and cut into sliding windows of one period (p = `find_length_rank`, rank 1, at least 8
points). A window's neighbours are its nearest windows in Euclidean distance, excluding trivial matches (windows that
start fewer than p points away, as in the matrix profile). Two window scores are computed:

| Component | What it does |
|---|---|
| D | Mean distance to the `k_dist` = 5 nearest non-trivial windows (plain raw-window kNN). |
| R | Largest absolute pointwise residual between the window and the mean of its `k_ref` = 10 nearest non-trivial windows. |

Each window score is spread to points (a point takes the mean over the windows that cover it), min-max scaled, and
robust-z normalised over the series (median and MAD, no labels). The point score is max(z(D), z(R)), min-max scaled.
Series with more than 20,000 windows use a stride above 1, so at most 20,000 windows are compared.

Each component alone on eval, scored with the earlier estimator (see the scoring note): D 0.6255, R 0.6501. We have not
rescored the components alone on current `main`.

**Related work.** D is the classic kNN outlier score on raw subsequences: distance to the k-th nearest neighbour [3]
or, as here, the mean over the k nearest [4], applied to sliding windows with the trivial-match exclusion of
time-series discords and the matrix profile [5, 6]. It is close to `Sub_KNN` in TSB-AD [1], but without per-window
z-normalisation and with the exclusion zone. R is our addition: averaging 10 neighbours before taking the residual
lowers the noise of the reference window, which in our synthetic tests raised point-anomaly detection from about 0.58
to 0.87 of a likelihood-ratio reference. Combining the two by the max of median/MAD robust z-scores is a standard
label-free normalisation, not taken from a specific method. VUS-PR is from [2].

## How it was developed

The eval labels are public, so here is exactly what was chosen where.

1. **Base detector D.** Window length, the 20,000-window cap, raw (not z-normalised) windows, spreading by averaging
   and the final min-max were written down before any run. `k` = 5 was chosen from {1, 5, 20} by mean VUS-PR on the 48
   `TSB-AD-U-Tuning.csv` series, in a version that compared windows with the training prefix (Tuning means 0.506, 0.508,
   0.503, so the choice is weak).
2. **Two changes made after seeing eval results of that prefix version.** We added the trivial-match exclusion zone as a
   leakage control, and then dropped the training prefix altogether as a protocol test. Neither was selected among
   alternatives by eval score, but both were decided with eval results of the earlier version in view. D without the
   prefix scored 0.6255 on eval.
3. **The neighbour-mean residual R and the fusion.** These came from a separate synthetic study (sine plus noise with
   planted anomalies, compared with a likelihood-ratio reference). Before scoring, we wrote down four variants, named
   the fused detector submitted here as the primary candidate with a pass rule (gain over D of at least 0.01 with a
   bootstrap CI above 0), and fixed `k_ref` = 10 with nothing tuned. All four were then scored on eval once. The primary
   candidate passed (paired gain over D +0.031, bootstrap 95% CI [+0.016, +0.048], earlier estimator) and was also the
   best of the four. It was designed after D's eval score was known.
4. **What the Tuning list says.** On the 48 tuning series (current `main`), the submitted detector scores 0.598 and D
   alone 0.593; the difference is +0.006 [-0.006, +0.020], so the Tuning list alone would not have separated them. A
   descriptive grid on the Tuning list (k_dist in {5, 10}, k_ref in {5, 10, 20}) ranges from 0.595 to 0.613; the
   submitted (5, 10) is 0.015 below the best cell (5, 20). We did not change the configuration after this grid.

So this is follow-up development with eval results in view, not an untouched-test result. One run, no seeds (the
detector is deterministic).

The detector receives only the series, as `Run_Detector_U.py` passes it to `run_Unsupervise_AD`. It does not use the
training-prefix length, the filename, the dataset name or the labels. There is one global configuration
(`Optimal_Uni_algo_HP_dict['KNN_MeanRef']`). It runs on CPU: 593 s for all 350 series on one thread (at most 5.3 s per
series), 268 s on four threads. It uses torch (already a repo requirement) for the distance computation and adds no dependency.

## Reproduce

From a fresh clone of `main` (303dffb) with this PR's branch checked out, in a new environment built as the README says
(Python 3.11.18, numpy 1.26.4, torch 2.15.0, scikit-learn 1.9.1, pandas 3.0.6, scipy 1.17.1; CPU only):

```bash
git clone https://github.com/TheDatumOrg/TSB-AD.git && cd TSB-AD
git fetch https://github.com/Ipingpong1/TSB-AD.git knn-meanref && git checkout FETCH_HEAD
conda create -p ../env python=3.11 && conda activate ../env
pip install -r requirements.txt
pip install -e .
# put the TSB-AD-U csv files in Datasets/TSB-AD-U/ (we symlinked them)
cd benchmark_exp
mkdir -p eval/metrics/uni                     # the script does not create its save_dir
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 python Run_Detector_U.py --AD_Name KNN_MeanRef --save True
cp eval/metrics/uni/KNN_MeanRef.csv leaderboard_results/Uni_KNN_MeanRef.csv
```

The included CSV is the output of exactly this run (unmodified `Run_Detector_U.py`, all 350 series, one pass, 39 min
wall on 4 CPU threads, of which 268 s is the detector and the rest `get_metrics`). It agrees with our earlier run, made
in a different environment (Python 3.13, numpy 2.3.5, torch 2.11.0) through a resumable loop with the same calls, to
within 1.3e-15 on every metric of every series (VUS-PR: max difference 0.0, mean 0.6410050658 both times).

## Note on scoring versions

All numbers above use `find_length_rank` and `get_metrics` from current `main` (303dffb). With the estimator in the
pip release the same detector scores 0.6566. The two estimators return a different period on 27 of the 350 series
(mostly 125 in the pip release, 4 or 5 on `main`); on those 27 the mean VUS-PR is 0.832 (pip) and 0.630 (`main`), and
on the other 323 the per-series scores are identical. The period sets both the detector's window and the VUS buffer, and
we have not separated the two effects.

## References

1. Q. Liu and J. Paparrizos. The Elephant in the Room: Towards A Reliable Time-Series Anomaly Detection Benchmark. NeurIPS 2024 Datasets and Benchmarks.
2. J. Paparrizos, P. Boniol, T. Palpanas, R. S. Tsay, A. Elmore, M. J. Franklin. Volume Under the Surface: A New Accuracy Evaluation Measure for Time-Series Anomaly Detection. PVLDB 15(11), 2022.
3. S. Ramaswamy, R. Rastogi, K. Shim. Efficient Algorithms for Mining Outliers from Large Data Sets. SIGMOD 2000.
4. F. Angiulli and C. Pizzuti. Fast Outlier Detection in High Dimensional Spaces. PKDD 2002.
5. E. Keogh, J. Lin, A. Fu. HOT SAX: Efficiently Finding the Most Unusual Time Series Subsequence. ICDM 2005.
6. C.-C. M. Yeh et al. Matrix Profile I: All Pairs Similarity Joins for Time Series. ICDM 2016.

License: Apache-2.0. Contact: Matias Ortiz Diez, Courant Institute of Mathematical Sciences, New York University (mo2273@nyu.edu).

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01GkKtPVEpHR1zsHXkeDDqBx
