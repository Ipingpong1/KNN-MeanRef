# Pre-registration: follow-ups 5 and 6 (written 2026-12-09 after F4, before running)

## F6 (validity, run first): does our evaluation pipeline reproduce published TSB-AD-U numbers?
Raw kNN (0.626) and V3 (0.657) both exceed the best published TSB-AD-U VUS-PR (LEAP 0.619). Before believing that,
run TSB-AD's own Sub-PCA (official tuned HP) and Sub-KNN (official tuned HP) through the exact evaluation code used for
B0-V4 on the same 350 Eval series. Published TSB-AD-U leaderboard VUS-PR: Sub-PCA 0.42, Sub-KNN 0.35.
Pass: both within +/-0.03 of the published value. Fail: our pipeline is not comparable with published numbers; all
"beats published" statements are withdrawn (relative comparisons B0 vs V3 still stand).
Also record whether B0's MinMax + spread + VUS-PR(slidingWindow = find_length rank 1) matches TSB-AD's own run path.

## F5 (mechanism): are the V2 gains where the theory says?
Theory: the mean-of-k reference helps point-like anomalies (single points), not long ones. Using the Eval labels,
compute per series the median anomaly-segment length (in points) and its ratio to the window w.
Prediction P5: the paired VUS-PR gain V2 - B0 is larger on series whose median anomaly length <= 3 points than on series
with median length > w: difference of mean gains >= 0.03, bootstrap CI (over series) excluding 0. Also report the
Spearman correlation between per-series gain and log anomaly length (predicted negative). Kill: P5 fails -> the real-data
gain is not explained by the ideal-observer mechanism.
