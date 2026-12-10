# Pre-registration: ideal-observer gate for anomaly detection, written 2026-12-09 before any detector beyond two numpy references ran

Asked by Matias ("yes, go for it") after the forecasting gate was killed: move the ideal observer to a task that *is*
detection, and test whether efficiency says something that AUROC/VUS rankings cannot.

## What efficiency can and cannot add (stated up front)
Within one condition (type x strength), efficiency = (d_a / d_a_ideal)^2 is a monotone function of AUROC, so it ranks
detectors exactly as AUROC does. It cannot reorder a leaderboard. What it adds is an absolute reference: how far
each detector is from the best possible detector on the same data (headroom), comparable across anomaly types whose
difficulty differs. So the gate tests headroom, not reranking.

## Design
- Series: background sin(2*pi*t/50 + random phase) + N(0, 0.3^2) white noise. A clean train prefix of 2000 points,
  then a test segment of 1000 points. Positive = one anomaly in the test segment; negative = none.
- 4 types x 2 strengths, calibrated in the container so the ideal detector's AUC is ~0.90 (low) and ~0.95-0.98 (high):
  spike (one point +/-a; a = 1.35, 1.65), level shift (50 points +/-a; a = 0.155, 0.19), variance increase
  (100 points, noise sd x a; a = 1.24, 1.36), shape (one period replaced by a blend toward double frequency; a = 0.135, 0.18).
- 200 positives per cell, 200 + 200 negatives (A/A). Seeds fixed in run_ad.py.
- Ideal detector: GLRT with known background and noise sd, maximised over the unknown location (and sign).
  Plug-in GLRT (background fit by least squares on the train prefix) is reported as an achievable, type-aware reference.
- Detectors (unsupervised, each fits only on its own series' clean prefix where the API allows): seasonal-difference
  one-liner, numpy Sub-KNN (window 50), MiniRocket-kNN (H5 code, unchanged), TSB-AD Sub-KNN, Sub-PCA, IForest,
  TSPulse zero-shot. A detector that cannot be run is dropped and named.
- Series-level score = max point score over the test segment. AUC of positives vs all 400 negatives, d_a = sqrt2 * Phi^-1(AUC).
- Bootstrap: 1000 resamples of positives and negatives (shared across detectors and the ideal).

## Rule (low strength, ideal AUC ~0.9)
- Headroom type: the best detector's efficiency has a 95% upper CI below 0.5.
- ALIVE: headroom in >= 2 of 4 types AND MiniRocket-kNN vs TSPulse efficiency differs significantly (CI excludes 0) in >= 1 type.
- KILL: no headroom type (some existing detector is within a factor 2 of optimal on every type). Then off-the-shelf
  detectors are already near-optimal on clean synthetic anomalies and the leaderboard gaps are not about detection power.
- MIXED: anything else.
## Gate 0
(a) A/A AUC of every detector in [0.42, 0.58]; (b) ideal AUC at the low strength in [0.85, 0.95] for all 4 types.

## Pilot (container, 60 per cell, numpy references only; NOT the gate)
Sub-KNN efficiency: level 0.03, shape 0.02, spike 0.07, variance 0.81. Seasonal-difference: spike 0.11, others <= 0.08.
The plug-in GLRT reaches efficiency 0.91-1.05, so the ideal is achievable from the train prefix.
This pilot already suggests headroom exists, so the KILL branch is unlikely; the informative parts are which types have
headroom for the strong detectors (MiniRocket-kNN, TSPulse, Sub-PCA) and whether those two differ.

## Known limits
- Synthetic periodic background with white Gaussian noise is far simpler than TSB-AD series. Transfer to the leaderboard is not tested here.
- Strengths are set near the ideal detector's threshold, where all practical detectors look worst. TSB-AD anomalies are
  often far stronger, where everyone saturates.
- One background, one period, one anomaly per series, series-level scoring (not VUS-PR on point labels).
