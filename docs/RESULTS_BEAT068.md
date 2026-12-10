# Result: is CHARM (kNN) 0.680 beatable? (PREREG_BEAT068.md, desktop, 2026-12-10)

A (validity): PASS. Syntropic reproduced exactly: 0.6692 on 350 Eval series, per-series max diff 0.000002.
   CHARM_kNN's per-series table in the repo averages 0.6776 (leaderboard shows 0.68).
B (complementarity, descriptive): our V3 beats Syntropic on 167/350 series (118 by > 0.05). Per-series-best ceiling
   max(Syntropic, B0, V2) = 0.772 (uses labels; not achievable). Syntropic wins big on OPPORTUNITY (0.72 vs 0.09),
   YAHOO, Exathlon; V3 wins on SVDB (0.74 vs 0.42), MITDB, MGAB, Stock, UCR, WSD.
C (synthetic efficiency): C1 HELD (Syntropic leaves shape headroom: eta 0.02). C2 FAILED (WSK no better than Sub-KNN on level).
   Full Syntropic eta at low strength: level 0.004, shape 0.023, spike 0.33 (best of all detectors), variance 0.20
   (raw Sub-KNN 0.75). The real-benchmark leader is among the weakest on our synthetic grid except for spikes.
D (fusion attempt): FAILS. On the 48 Tuning series every non-zero weight lowered VUS-PR (best (0.5,0.5): 0.6489 vs
   Syntropic 0.6528), so the pre-registered pick is Syntropic alone; no Eval run was made.

## What this means
- 0.68 was not beaten. Adding our kNN scores to Syntropic by weighted score fusion does not help even though the two
  win on different series: the complementarity is per series (which detector to trust), not per point.
- Ideal-observer angle weakened: efficiency on the synthetic grid (sine + white noise, anomalies near threshold) does
  not predict real TSB-AD-U ranking (Syntropic tops the real board but is weak on the grid except for spikes). The
  synthetic grid does not represent the benchmark's anomalies or backgrounds.
- The only visible route to > 0.68 is per-series detector SELECTION (ceiling 0.77 with oracle choice). Unsupervised
  model selection for TSAD is an existing line of work (e.g. TSB-AutoAD from the TSB-AD lab), so this is crowded, and
  without labels most selectors recover only a fraction of the oracle gap.
