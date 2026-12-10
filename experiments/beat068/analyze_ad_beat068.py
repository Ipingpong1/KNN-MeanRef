"""Apply PREREG_GATE_AD.md. Series-level AUC per (type, strength), efficiency vs ideal GLRT, bootstrap CIs."""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)  # copy of ../analyze_ad.py; only this line, ORDER and the appended C1/C2 block differ
from ad_core import *
OUT = os.path.join(HERE, "out"); B = 1000
ORDER = ["sdiff", "subknn_np", "minirocket_knn", "tsbad_subknn", "tsbad_subpca", "tsbad_iforest", "tspulse", "syn_wsk", "syn_diffz", "syn_wsk_diffz", "syntropic"]
d = np.load(os.path.join(OUT, "data.npz")); typ, amp = d["typ"], d["amp"]
dets = [m for m in ORDER if os.path.exists(os.path.join(OUT, m + ".npy"))]
print("detectors:", dets, "| missing:", [m for m in ORDER if m not in dets])
S = {m: np.load(os.path.join(OUT, m + ".npy")) for m in dets}
n0 = np.where((typ == "none") & (amp == 0))[0]; n1 = np.where((typ == "none") & (amp == 1))[0]
nall = np.where(typ == "none")[0]

print("\n== Gate 0 ==")
ok = True
for m in dets:
    aa = auc(S[m][n0], S[m][n1]); g = 0.42 <= aa <= 0.58; ok &= g
    print(f"{m:15s} A/A AUC {aa:.3f} {'PASS' if g else 'FAIL'}")
rng = np.random.default_rng(5)
cells = sorted({(t, a) for t, a in zip(typ, amp) if t != "none"})
IA = {}
for t_, a in cells:
    st = np.load(os.path.join(OUT, f"ideal_{t_}_{a}.npy")); npos = int(((typ == t_) & (amp == a)).sum())
    pos, neg = st[:npos], st[npos:]
    IA[(t_, a)] = (pos, neg, auc(pos, neg))
lo = [IA[c][2] for c in cells if c[1] == min(a for t, a in cells if t == c[0])]
g = all(0.85 <= v <= 0.95 for v in lo); ok &= g
print("ideal AUC at the low strength (target 0.85-0.95):", [round(v, 3) for v in lo], "PASS" if g else "FAIL")
print("GATE 0:", "PASS" if ok else "FAIL")

print("\n== Per cell: AUC, efficiency eta = (d_a / d_a_ideal)^2 with 95% bootstrap CI ==")
best_eta = {}; diff_mk_tp = {}
for t_, a in cells:
    s = np.where((typ == t_) & (amp == a))[0]
    ipos, ineg, ia = IA[(t_, a)]; dI = d_a(ia)
    line = f"[{t_} a={a}] ideal AUC {ia:.3f} (d_a {dI:.2f})"
    etas = {}; boots = {}
    bi = [(rng.integers(0, len(s), len(s)), rng.integers(0, len(nall), len(nall))) for _ in range(B)]
    bI = np.array([d_a(auc(ipos[i], ineg[j])) for i, j in bi])
    for m in dets:
        A = auc(S[m][s], S[m][nall]); e = max(d_a(A), 0)**2/dI**2
        be = np.array([max(d_a(auc(S[m][s][i], S[m][nall][j])), 0)**2/bI[k]**2 for k, (i, j) in enumerate(bi)])
        etas[m] = e; boots[m] = be
        ci = np.percentile(be, [2.5, 97.5])
        line += f"\n    {m:15s} AUC {A:.3f}  eta {e:.3f} [{ci[0]:.3f},{ci[1]:.3f}]"
    pp = os.path.join(OUT, f"plugin_{t_}_{a}.npy")
    if os.path.exists(pp):
        st = np.load(pp); npos = len(ipos); A = auc(st[:npos], st[npos:])
        line += f"\n    {'plugin GLRT':15s} AUC {A:.3f}  eta {max(d_a(A),0)**2/dI**2:.3f}  (reference: type-aware, background fit on train prefix; not a competitor)"
    print(line)
    if a == min(x for t2, x in cells if t2 == t_):
        bm = max(etas, key=etas.get); best_eta[t_] = (bm, etas[bm], np.percentile(boots[bm], 97.5))
        if "minirocket_knn" in etas and "tspulse" in etas:
            dd = boots["minirocket_knn"] - boots["tspulse"]
            diff_mk_tp[t_] = (etas["minirocket_knn"] - etas["tspulse"], np.percentile(dd, [2.5, 97.5]))

print("\n== Verdict (low strength, ideal AUC ~0.9) ==")
head = [t_ for t_, (m, e, hi) in best_eta.items() if hi < 0.5]
near = [t_ for t_, (m, e, hi) in best_eta.items() if e >= 0.8]
for t_, (m, e, hi) in best_eta.items():
    print(f"{t_:9s} best {m} eta {e:.3f} (upper CI {hi:.3f})")
for t_, (dd, ci) in diff_mk_tp.items():
    print(f"{t_:9s} eta(MiniRocket-kNN) - eta(TSPulse) = {dd:+.3f} CI [{ci[0]:+.3f},{ci[1]:+.3f}]")
sig_mt = [t_ for t_, (dd, ci) in diff_mk_tp.items() if ci[0] > 0 or ci[1] < 0]
print("headroom types (best eta upper CI < 0.5):", head)
print("types with significant MiniRocket-kNN vs TSPulse difference:", sig_mt)
if len(head) >= 2 and len(sig_mt) >= 1:
    v = "ALIVE"
elif len(head) == 0:
    v = "KILL"
else:
    v = "MIXED"
print("VERDICT:", v)

# ---- appended for PREREG_BEAT068 step C (same AUC / d_a / eta definitions, fresh bootstrap with its own seed) ----
print("\n== PREREG_BEAT068 step C predictions ==")
rng2 = np.random.default_rng(68)
def eta_ci(m, t_, a):
    s = np.where((typ == t_) & (amp == a))[0]; ipos, ineg, ia = IA[(t_, a)]
    e = max(d_a(auc(S[m][s], S[m][nall])), 0)**2/d_a(ia)**2; be = []
    for _ in range(B):
        i, j = rng2.integers(0, len(s), len(s)), rng2.integers(0, len(nall), len(nall))
        be.append(max(d_a(auc(S[m][s][i], S[m][nall][j])), 0)**2/d_a(auc(ipos[i], ineg[j]))**2)
    return e, np.percentile(be, [2.5, 97.5])
a_lo = min(a for t, a in cells if t == "shape")
for m in ("syntropic", "syn_wsk_diffz"):
    if m in S:
        e, ci = eta_ci(m, "shape", a_lo)
        print(f"C1 [{m}] shape a={a_lo}: eta {e:.3f} CI [{ci[0]:.3f},{ci[1]:.3f}] -> upper CI < 0.5: {'HOLDS' if ci[1] < 0.5 else 'FAILS'}")
for a in sorted(a for t, a in cells if t == "level"):
    ew, _ = eta_ci("syn_wsk", "level", a)
    for ref in ("subknn_np", "tsbad_subknn"):
        er, _ = eta_ci(ref, "level", a)
        print(f"C2 level a={a}: eta WSK {ew:.4f} vs {ref} {er:.4f}, ratio {ew/max(er,1e-12):.2f} -> >= 3x: {'HOLDS' if ew >= 3*er else 'FAILS'}")
