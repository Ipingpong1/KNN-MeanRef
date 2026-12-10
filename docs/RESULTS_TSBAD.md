# Follow-up 4 result (desktop, 2026-12-09): k-neighbour-mean reference on TSB-AD-U Eval (350 series)
| Arm | VUS-PR | AUC-PR |
|---|---|---|
| B0 raw kNN (overnight U2, reproduced exactly) | 0.6255 | 0.5750 |
| V1 distance to mean of 10 neighbours | 0.6267 | 0.5709 |
| V2 max abs residual to mean of 10 neighbours | 0.6501 | 0.5803 |
| V3 max robust-z(B0, V2) | 0.6566 | 0.5938 |
| V4 max robust-z(B0, PAI-style point deviation) | 0.6235 | 0.5971 |
Paired bootstrap (VUS-PR): V1-B0 +0.001 [-0.007,+0.010]; V2-B0 +0.025 [+0.006,+0.044]; V3-B0 +0.031 [+0.016,+0.048];
V4-B0 -0.002 [-0.030,+0.027]; V3-V4 +0.033 [+0.001,+0.065].
P4a (V1 = B0, null predicted) HELD. P4b (V3 >= B0 + 0.01, CI > 0) HELD.
Largest gains: YAHOO +0.14 (30 series), WSD +0.08, SMD +0.03, UCR +0.03; losses Exathlon -0.02. No tuning; k = 10 fixed.
Caveat: B0 (0.626) already exceeds LEAP's published 0.619, which is suspicious until the evaluation pipeline reproduces
published TSB-AD numbers for standard methods (follow-up 6).

# Follow-up 5 (mechanism), run 2026-12-10: P5 HELD
Gain V2 - B0 by median anomaly length: short (<= 3 pts, n=57) +0.127 [+0.054,+0.210]; between (n=104) +0.026 [-0.009,+0.062];
long (> w, n=189) -0.007 [-0.019,+0.006]. Short minus long +0.134 [+0.058,+0.216]. Spearman(gain, log length) -0.19, p=0.0003.
Caveat: the short group is dominated by YAHOO (27 of 57, +0.19) and 4 UCR series (+0.53); other short sources ~0.
A within-source test would be stronger; the mechanism evidence rests mostly on YAHOO.
# Follow-up 6 (validity): interrupted by the disconnect at 85/350 series, resumed 2026-12-10 ~04:26 UTC; no verdict yet.
Official TSB-AD script uses slidingWindow = find_length_rank(rank=1), same as ours.

# Follow-up 6 (validity), completed 2026-12-10: PASS
Through our evaluation path on all 350 Eval series: Sub-PCA 0.4235 (published 0.42), Sub-KNN 0.3499 (published 0.35).
Per file, 343 of 350 match the TSB-AD published table within 0.01; the outliers are mostly 4 SMAP files.
TSB-AD's own get_metrics gives identical VUS-PR on B0 for 5 checked series. Our sliding window matches the official script.
One difference: B0/V3 spread each window score over all points the window covers (overnight code); TSB-AD's detectors
assign it to the window centre. That is a detector design choice, not an evaluation difference.
Consequence: raw kNN 0.626 and V3 0.657 are on the same scale as published TSB-AD-U numbers. They exceed LEAP's 0.619
(2610.35190), subject to LEAP using the same 350-series Eval list and VUS-PR code (not verified) and to B0's design
having been chosen without looking at Eval (overnight thread to confirm).

# 2026-12-10: correction after the community TSB-AD leaderboard (updated Oct 20 2026)
Earlier I called the leaderboard stale: wrong. The static benchmark table (Sub-PCA 0.42 top) is old; the community
leaderboard has CHARM (kNN) 0.68, Syntropic 0.67, CHARM (ZS) 0.61, VERITY-AD 0.61, Time-RCD+MAFT 0.59.
- CHARM_kNN (TSB-AD PR #74): semi-supervised (training reference), cosine kNN on a pretrained CHARM embedding plus
  L2 kNN on per-window statistics [std, range, max, min, mean], multiscale windows 16-512, per-scale z then max.
- Syntropic (PR #82, merged Oct 20): training-prefix reference; weighted 2:1:0.5 of multiscale window-statistics kNN
  (k=3, prefix-standardised), DiffZ (robust z of |first differences| vs prefix, a point-anomaly detector) and zero-shot
  Time-RCD. 0.6692. Weights picked on the 48 tuning series after seeing a first eval run (authors say so).
  Per-series CSV: benchmark_exp/leaderboard_results/Uni_Syntropic.csv.
- CHARM_ZS: no training reference (IForest-selected pseudo-clean reference). 0.615.
What is left of our claim:
- V3 (0.657) is not state of the art. It is below both prefix-using leaders.
- In the no-training-data setting (our B0/V3 use only the series itself, no prefix, no tuning), V3 0.657 and raw kNN
  0.626 sit above CHARM_ZS 0.615 among the visible rows. Not checked: rows below the screenshot, VERITY-AD's setting.
Ideal-observer angle: the leaders converged empirically on what the efficiency analysis says raw kNN lacks:
window mean (level), std/range (variance), max/min and first differences (spikes). The analysis explains why their
components help; it does not give a new method. The open, testable question is whether headroom remains for these
leaders per anomaly type (run WSK/DiffZ/CHARM components on the synthetic efficiency grid).
