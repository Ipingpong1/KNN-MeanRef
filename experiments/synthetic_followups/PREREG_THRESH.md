# Pre-registration: detection thresholds and the cost of per-window z-normalisation (written 2026-12-09, before running)

Motivation: the overnight thread found that plain kNN on raw windows scores ~0.626 VUS-PR on TSB-AD-U and that per-window
z-normalisation costs ~0.15. Prediction from detection theory: z-normalising each window throws away the window's mean
and scale, which carry nearly all the evidence for spike, level-shift and variance anomalies, but little of it for
shape anomalies. Prior work (PAI 2606.08935) already argues representation detectors are "amplitude-blind"; this
test asks whether the ideal-observer threshold makes that quantitative per type.

Design: same generator as PREREG_GATE_AD.md (sine period 50 + N(0,0.3^2), 2000-point clean prefix, 1000-point test).
For each type, a geometric amplitude grid; 150 positives per amplitude, 300 negatives shared.
Threshold a90 = amplitude at which the detector's series-level AUC reaches 0.90 (linear interpolation in log a).
Threshold efficiency = (a90_ideal / a90_det)^2 for spike, level and shape (evidence grows with amplitude^2), and
((a90_ideal - 1) / (a90_det - 1))^2 for variance (sd ratio). Detectors that never reach 0.90 on the grid get efficiency < bound.
Detectors (numpy, run in the container): seasonal difference; Sub-KNN raw (prefix); Sub-KNN z-normalised per window
(prefix); Sub-KNN raw self-join on the full series (no prefix, exclusion zone +/- 50); moving variance (window 50, prefix-standardised).
Bootstrap: 300 resamples for CI of each threshold.

Rule: z-normalisation is "amplitude-blind as predicted" if its threshold efficiency is < 0.5x that of raw Sub-KNN on
>= 2 of {spike, level, variance} AND >= 0.7x on shape. Otherwise the prediction fails (reported either way).
Secondary (descriptive): does the self-join (no prefix) lose efficiency vs prefix kNN.
