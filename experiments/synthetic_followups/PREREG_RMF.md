# Pre-registration: kNN noise-doubling ceiling and an ideal-observer-guided kNN detector (written 2026-12-09, before running)

Theory. A 1-NN detector compares each test window with the nearest clean train window. That reference carries its own
noise, so the residual has variance 2*sigma^2 instead of sigma^2: for a known-shape anomaly the evidence (d'^2) halves,
an efficiency ceiling of ~0.5. Averaging the k nearest train windows cuts the reference noise to sigma^2/k, so the
ceiling rises to k/(k+1) (0.91 for k = 10). Separately, a distance (sum of squares) score is an energy detector; it
wastes evidence on level shifts and shape changes, where a matched filter on the residual is optimal.
Follow-up 1 measured raw 1-NN threshold efficiency: spike 0.47, level 0.26, variance 0.69, shape 0.22.

Detectors (same data and threshold method as PREREG_THRESH.md, 150 positives per amplitude, 300 negatives):
- knn_raw: 1-NN distance (from follow-up 1, rerun).
- nn1_maxres: max |residual| against the 1-NN reference window.
- k10_maxres: max |residual| against the mean of the 10 nearest train windows.
- k10_dist: distance to the mean of the 10 nearest train windows.
- RMF (residual matched-filter bank, type-agnostic): reference = mean of 10 nearest train windows; per window compute
  spike stat max|r|, level stats max |sum r|/sqrt(L) for L in {10, 25, 50}, shape-free energy sum r^2; z-score each stat
  by its distribution on the train prefix (train windows scored against other train windows, exclusion zone +/-50);
  window score = max z over stats; series score = max over windows.
- plugin GLRT (type-aware reference, background fit on prefix) for comparison.

Predictions (each scored separately):
P1 nn1_maxres spike efficiency in [0.35, 0.60] (the 0.5 ceiling).
P2 k10_maxres spike efficiency >= 0.75.
P3 RMF efficiency >= 1.5x knn_raw on at least 3 of 4 types, and RMF >= 0.5 on at least 3 of 4 types.
If P3 holds, RMF goes to TSB-AD-U (follow-up 4, separate pre-registration).
