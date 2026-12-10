# What a TSB-AD-U leaderboard submission consists of

Sources, read on 2026-12-10 in the local clone `ideal-observer-ad/beat068/repo` (thedatumorg/TSB-AD, main at 303dffb):
`benchmark_exp/README.md`, `benchmark_exp/Run_Detector_U.py`, `git show --stat` of the commits below, and the public
description of the Syntropic pull request (thedatumorg/TSB-AD PR 82, read-only).

## What the repo's guide asks for (`benchmark_exp/README.md`, "The second way", preferred for the leaderboard)

1. `TSB_AD/models/<Name>.py`: the detector. It should subclass `BaseDetector` (`TSB_AD/models/base.py`), expose
   `fit(X)` and `decision_function(X)` with `X` of shape `(n_samples, n_features)`, and set `decision_scores_`
   (one score per timestamp, higher = more anomalous).
2. `TSB_AD/model_wrapper.py`: a runner `run_<Name>(data, **HP)` (unsupervised) or `run_<Name>(data_train, data_test, **HP)`
   (semi-supervised) that returns a 1-D array as long as the input, and the name added to `Unsupervise_AD_Pool` or
   `Semisupervise_AD_Pool`. `Run_Detector_U.py` raises if the name is in neither. Models are imported lazily inside the runner.
3. `TSB_AD/HP_list.py`: `Optimal_Uni_algo_HP_dict['<Name>']` (required, the single config `Run_Detector_U.py` uses).
   `Uni_algo_HP_dict['<Name>']` (search grid for `HP_Tuning_U.py`) is optional.
4. Verify with `Run_Detector_U.py` and submit the evaluation results under `benchmark_exp/leaderboard_results/`.
5. Open a pull request to `main`. The maintainers say they test and evaluate the method themselves and then add it to the leaderboard.

## What merged submissions actually changed

| Submission | Commits | Files |
|---|---|---|
| Syntropic (PR 82, merged as fe4de82) | d27e228, 30c1dc0 | `TSB_AD/models/Syntropic.py` (+139), `TSB_AD/model_wrapper.py` (+5 -1: pool entry + `run_Syntropic`), `TSB_AD/HP_list.py` (+1), `benchmark_exp/leaderboard_results/Uni_Syntropic.csv` (+351) |
| VERITY-AD | 93cd678, 0902d66 | compiled `.so` in `TSB_AD/models/`, `HP_list.py` (+2), `model_wrapper.py` (+8 -1), `benchmark_exp/leaderboard_results/Uni_VERITY.csv` |
| CHARM (PR 56 / PR 74) | b4d86fa and later | standalone `benchmark_exp/Run_CHARM.py` + README, per-series tables (needs an API key) |
| MMPAD (PR 57) | bda0289 | `TSB_AD/models/MMPAD.py` + `mmpad/` package, `HP_list.py`, `model_wrapper.py`, `main.py` |

The leaderboard page itself (`docs/index.html`, `docs/static/leaderboard/TSB-AD-updated.html`) was edited by the
maintainer (qhliu26, commit e0165aa), not by the submitters. Nothing in a submission touches the top-level README.

## Files our submission adds or changes (all done on local branch `knn-meanref`)

| File | Change |
|---|---|
| `TSB_AD/models/KNN_MeanRef.py` | new, the detector (subclass of `BaseDetector`) |
| `TSB_AD/model_wrapper.py` | `'KNN_MeanRef'` added to `Unsupervise_AD_Pool`; new `run_KNN_MeanRef(data, ...)` |
| `TSB_AD/HP_list.py` | `Optimal_Uni_algo_HP_dict['KNN_MeanRef'] = {'k_dist': 5, 'k_ref': 10, 'periodicity': 1, 'min_window': 8, 'max_windows': 20000}` |
| `benchmark_exp/leaderboard_results/Uni_KNN_MeanRef.csv` | new, 350 rows + header |

No `Uni_algo_HP_dict` grid entry (optional; Syntropic did not add one either). No docs or README edits.

## Results CSV format (`Uni_Syntropic.csv`)

Header, exactly: `file,Time,AUC-PR,AUC-ROC,VUS-PR,VUS-ROC,Standard-F1,PA-F1,Event-based-F1,R-based-F1,Affiliation-F`.
One row per series of `Datasets/File_List/TSB-AD-U-Eva.csv` (350), in list order, full float precision. `Time` is the
detector's seconds per series. It is what `Run_Detector_U.py --save True` writes to `eval/metrics/uni/<Name>.csv`.

## Sections of the Syntropic PR description (the template we mirror)

1. One-line summary naming the detector and the results file.
2. Eval results table (350 series, official `get_metrics`): VUS-PR, AUC-PR, VUS-ROC, AUC-ROC, Affiliation-F.
3. `## Method`, with credit to prior work and each component's score alone.
4. `## How it was developed`: explicit account of what was chosen on Tuning, what was seen on Eval and when.
5. A paragraph on what the detector receives (series only, no filename, no labels), the single global config and the runtime.
6. `## Reproduce`: the `Run_Detector_U.py` command and an independent rerun.
7. `## Note on scoring versions`: which `find_length_rank` the numbers use.
8. License and contact line.

## Not required, as far as the repo shows

No paper, no test suite, no CI. The maintainers rerun the detector, so it must run from a fresh clone with the repo's
own requirements (`requirements.txt` already lists torch, numpy, scikit-learn; we add no dependency).
