# Results: ideal-observer efficiency for anomaly detection (2026-12-09)

## Gate (PREREG_GATE_AD.md, desktop): ALIVE by the pre-registered rule
Gate 0 passed (A/A 0.48-0.54 for all 7 detectors; ideal AUC 0.87-0.93 at the low strength).
Efficiency at the low strength (ideal AUC ~0.9), best off-the-shelf detector per type:
| Type | Best detector | eta (95% CI) | MiniRocket-kNN | TSPulse ZS | TSB-AD Sub-KNN | Sub-PCA | IForest | plug-in GLRT |
|---|---|---|---|---|---|---|---|---|
| level shift | numpy Sub-KNN | 0.023 [.004,.056] | 0.002 | 0.000 | 0.009 | 0.001 | 0.000 | 0.94 |
| shape | TSB-AD Sub-KNN | 0.156 [.084,.273] | 0.000 | 0.000 | 0.156 | 0.000 | 0.000 | 0.97 |
| spike | seasonal diff | 0.162 [.097,.242] | 0.068 | 0.029 | 0.070 | 0.000 | 0.000 | 0.99 |
| variance | numpy Sub-KNN | 0.754 [.602,.918] | 0.110 | 0.430 | 0.590 | 0.000 | 0.027 | 1.02 |
- Headroom (best eta upper CI < 0.5) in 3 of 4 types; MiniRocket-kNN vs TSPulse differs only on variance, where
  **TSPulse is better** (-0.32 [-0.45,-0.19]). So efficiency on these synthetic anomalies does NOT explain why
  MiniRocket-kNN beats TSPulse on TSB-AD-U; if anything it points the other way.
- A plug-in detector that fits the background on the clean prefix reaches eta 0.94-1.02 everywhere: the optimum is
  achievable from the same data the detectors see. Off-the-shelf detectors leave most of the evidence unused.
- Raw-window kNN beats MiniRocket-kNN on every type, matching the overnight finding (raw kNN 0.626 vs MR-kNN 0.587 VUS-PR).
- Sub-PCA and TSB-AD IForest are at ~0 everywhere here (IForest's tuned window-100 setting misses even huge spikes).
Desktop notes: TSB-AD detectors ran unsupervised on the full series (no prefix API); per-series score normalisations
(MinMax) were removed so the series-level max is meaningful; TSB-AD Sub-KNN used its tuned window ~100.
Caveat: the gate's ALIVE branch was expected (pilot); the informative content is the table, not the verdict.

## Follow-up 1 (container): cost of per-window z-normalisation, threshold efficiency (AUC 0.9 point)
z-norm / raw kNN efficiency: level 0.35 [.29,.39], variance 0.62 [.45,.73], spike 0.80 [.69,.86], shape 1.40 [1.26,1.64].
Pre-registered prediction (< 0.5 on >= 2 amplitude types, >= 0.7 on shape) FAILED: only level drops below 0.5.
z-norm hurts all three amplitude types and helps shape, in the predicted direction but weaker than predicted.
Self-join kNN (no prefix) = prefix kNN on every type.

## Follow-ups 2-3 (container): the kNN noise-doubling ceiling
Threshold efficiency (spike / level / variance / shape):
- raw 1-NN distance: 0.48 / 0.28 / 0.80 / 0.22
- 1-NN max |residual|: 0.58 / 0.08 / 0.15 / 0.07   (theory: ceiling 0.5 on spike from reference noise; P1 held)
- mean-of-10-NN max |residual|: 0.87 / 0.10 / 0.24 / 0.10   (theory: 10/11 = 0.91; P2 held)
- mean-of-10-NN distance: 0.50 / 0.29 / 0.78 / 0.22   (energy detectors gain nothing from a cleaner reference)
- residual matched-filter bank (RMF): 0.75 / 0.61 / 0.44 / 0.26   (P3 FAILED: gains on spike and level, loses variance, no shape gain)
- plug-in GLRT (type-aware): 0.99 / 0.98 / 0.98 / 0.98
Takeaway: detection theory predicts kNN's losses quantitatively (reference noise halves point-anomaly evidence; energy
scores waste level-shift evidence), and the predicted fixes work where predicted. A single type-agnostic detector
did not get near the optimum on all types at once.

## Caveat on efficiency numbers
Efficiency of these nonlinear detectors depends on the operating point (fixed-strength AUC vs AUC-0.9 threshold give
different numbers, e.g. raw kNN spike 0.11 at a=1.35 vs 0.47 threshold efficiency with a grid to a=6). Compare like with like.
