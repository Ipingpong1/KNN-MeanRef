# Pre-registration: does the k-neighbour-mean reference transfer to TSB-AD-U? (written 2026-12-09, before running)

From follow-ups 2-3 (synthetic): comparing a test window with the MEAN of its k nearest clean windows instead of the
single nearest one removes the reference noise. For point-like anomalies scored by max |residual| this lifted efficiency
0.58 -> 0.87. For distance (energy) scores it changed nothing (0.48 -> 0.50).
Question: does this carry over to real data, on top of the plain raw-window kNN that scores ~0.626 VUS-PR on TSB-AD-U
(overnight thread)?

Detectors, all unsupervised on each full series, exactly the overnight raw-kNN setup (same window rule, same
exclusion zone, same scoring-to-points mapping, same evaluation code and split = TSB-AD-U eval set):
- B0: the overnight raw kNN (must reproduce its reported VUS-PR within 0.01, else stop and report).
- V1: distance to the mean of the k = 10 nearest non-trivial neighbour windows.
- V2: point score = max |residual| between the window and the mean of its k = 10 nearest neighbours, mapped to points as in B0.
- V3: per-series robust z-score (median/MAD) of B0 and of V2, point score = max of the two.
Predictions:
P4a (null predicted): |VUS-PR(V1) - VUS-PR(B0)| < 0.01.
P4b: VUS-PR(V3) - VUS-PR(B0) >= +0.01 with paired bootstrap (over series, 1000 draws) 95% CI excluding 0.
Kill: P4b fails -> the synthetic ceiling result does not move the real benchmark; report as a synthetic-only finding.
Caveat stated now: V3 resembles PAI's median/MAD fusion (2606.08935). A gain would need to be compared with a plain
PAI-style fusion (B0 + point median/MAD deviation) before claiming anything; that comparison is V4, reported descriptively:
- V4: max of robust z of B0 and robust z of |x_t - median(x)|/MAD(x) (PAI-style point deviation).
