# Pre-registration: is CHARM (kNN) 0.680 VUS-PR on TSB-AD-U beatable? (written 2026-12-10, before any run)

Context: community leaderboard (Oct 20 2026): CHARM (kNN) 0.680, Syntropic 0.669 (per-series CSV public), CHARM (ZS) 0.615.
Ours (no prefix, no tuning): raw-window kNN B0 0.6255, V3 = max robust-z(B0, V2) 0.6566, where V2 = max |residual|
to the mean of the 10 nearest non-trivial windows. CHARM's embedding/endpoint may not be runnable; Syntropic is
(TSB-AD repo, Run_Detector_U.py --AD_Name Syntropic).

## Step A (validity): reproduce Syntropic
Run Syntropic from the TSB-AD repo on the 350 Eval series. Pass: mean VUS-PR within 0.005 of 0.6692 and per-series
match with the repo's Uni_Syntropic.csv (report max abs difference). If it cannot be run, stop step D and say why.

## Step B (descriptive, free): complementarity on Eval from per-series scores already on disk
Per-series VUS-PR of Syntropic (repo CSV) vs our B0 / V2 / V3: number of series where ours is higher, mean of the
per-series max (a NON-achievable upper bound, reported only as a ceiling on what fusion could do).

## Step C (efficiency, synthetic grid from PREREG_GATE_AD.md, CPU): where do the leaders still leave evidence unused?
Run Syntropic's components WSK and DiffZ (and full Syntropic if Time-RCD runs) on ideal-observer-ad/out/data.npz
(prefix = first 2000 points as data_train). Report efficiency per type at both strengths, same analysis code.
Prediction C1: full Syntropic (or WSK+DiffZ) efficiency upper CI < 0.5 on shape at the low strength (headroom remains).
Prediction C2: WSK efficiency >= 3x raw Sub-KNN's on level shift (window mean feature).

## Step D (the attempt): fusion, chosen on the 48 Tuning series only, evaluated once on Eval
Candidate = Syntropic's own fused score + w_B * robustz(B0) + w_V * robustz(V2), robust z = median/IQR as in Syntropic,
point scores as each detector produces them. Grid: w_B, w_V in {0, 0.5, 1, 2} (16 combos, (0,0) = Syntropic).
Choose the combo with the highest mean VUS-PR on the Tuning list (TSB-AD-U-Tuning file list); ties -> smaller total weight.
Then ONE run on the 350 Eval series. No other choices may be made after seeing Eval.
Rule:
- BEATS: Eval VUS-PR >= 0.685 AND paired bootstrap (over series, 1000) of candidate - Syntropic has 95% CI > 0.
- MATCHES: CI > 0 vs Syntropic but VUS-PR in [0.670, 0.685).
- FAILS: otherwise (including if the tuning pick is (0,0)).
Stated now: 0.680 is a single-number leaderboard entry; a +0.005 margin is within what seeds/protocol differences can
produce, so even BEATS is a weak claim until CHARM is rerun on the same machine.
