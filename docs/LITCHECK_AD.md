# Lit check: ideal-observer efficiency for time-series anomaly / change detection (2026-12-09)
Two Opus search agents + my own checks. "Checked" = I fetched it myself; otherwise agent reading (full text via a summarising fetch tool, or abstract).

## Verdict: OPEN (no scoop), method borrowed from other fields
No paper grades TSAD detectors (kNN, Sub-PCA, IForest, TSPulse, MOMENT, deep AD) against an optimal detector per
anomaly type and strength, or reports efficiency / headroom. The method itself exists in statistics (learned
change-point detectors vs CUSUM / oracle LR) and in physics/imaging (CNN vs matched filter / ideal observer).
Expect reviewers to call it "known methodology moved to TSAD"; the contribution must be what the headroom map shows.

## Closest work
- Li, Fearnhead, Fryzlewicz, Wang, "Automatic change-point detection via deep learning", JRSSB 2024 (2211.03860). NNs vs
  CUSUM at SNR scaled to the detection boundary; a multi-type test includes an oracle LR classifier (0.906 vs NN 0.866).
  Bespoke trained NNs, no TSAD methods, no efficiency metric. Closeness 3.
- Itkin, quickest detection of LLM hallucination onset (2606.12476): learned CUSUM captures ~1/4.5 of the information
  rate vs a Lorden bound. Closest "fraction of optimum" framing, not TSAD. Closeness 2.
- Zabolotnii (2605.23419): LLR approximations vs explicit oracle CUSUM (delay at fixed ARL). No ML. Closeness 2.
- Zhu, Carpentier, Verbeke, "When foundation models are one-liners" (ICLR 2026; arXiv id unconfirmed, agent saw a
  mismatch): TSFM residual detectors (MOMENT, Chronos, TimesFM, Time-MoE, TSPulse) no better than moving-variance
  one-liners on TSB-AD-U. No synthetic strength, no optimum. Motivating result. Closeness 2.
- PAI (2606.08935, checked abstract): representation detectors incl. TSPulse are amplitude-blind; adding median/MAD and
  mean-shift scores roughly doubles VUS-PR on TSB-AD-U-Eva; per-type (amplitude vs pattern) breakdown. Closest
  mechanistic "why", no optimum. Closeness 2-3.
- GutenTAG/TimeEval (Schmidl et al. VLDB 2022), Rewicki et al. 2023 (16 UCR anomaly types), TSB-AD (point vs sequence
  split): per-type rankings, no optimal reference. Closeness 2-3.
- Gabbard 2018 (GW CNN vs matched filter), Zhou & Anastasio (imaging ideal observer), Anders 2025 (2512.13542, DL vs
  matched filter / energy detector on 1-D signals): method precedent. Closeness 1-2.

## Correction to our H5 claim (important)
H5 said MiniRocket-kNN 0.587 VUS-PR beats the best published 0.552 on TSB-AD-U. Not true as of Dec 2026:
- LEAP (2610.35190, 27 Oct 2026, checked abstract): 0.619 +/- 0.002 on 350 held-out TSB-AD-U series; TSB-AD-M 0.518.
- PAI (2606.08935): PaAno+PAI and TSPulse-FT+PAI ~0.58 on TSB-AD-U-Eva (agent read, not checked by me).
- 0.552 is probably PaAno+ (2606.20055). TSPulse is quoted at ~0.52-0.54. Official leaderboard is stale (Sub-PCA 0.42).
Need to match split and tuning protocol with LEAP before any claim.

## Searches with nothing found
ideal/Bayes-optimal/oracle detector + TSAD benchmark; d' / SDT + TSAD; minimax detection boundary used to grade TSAD
methods; TSPulse/MOMENT/Chronos on controlled-strength synthetic anomalies vs optimum; "minimum detectable" sweeps.
Not searched by hand: NeurIPS/KDD 2026 accepted lists; LEAP Appendix H (per-type tables) unread.
