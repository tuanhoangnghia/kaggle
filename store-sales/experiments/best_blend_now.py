import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from blend import load_test, read_log1p, dist_matrix, optimal_weights, two_way, rms, predict_score
ids = load_test().id.values
F = {"cand_m1.csv": .38956, "cand_m1b.csv": .41423, "cand_m1v2.csv": .37254, "cand_m7.csv": .37653,
     "cand_m7g.csv": .37344, "cand_m1sel.csv": .37184, "009_OWN4_allsel_holdoutw.csv": .37015,
     "008_OWN3_holdoutw.csv": .37008, "011_OWN6_v3_zr365.csv": .37128}
names = list(F); P = [read_log1p(ROOT/"submissions"/n, ids) for n in names]
S = np.array([F[n] for n in names]); D = dist_matrix(P)
# sanity: 008 = 0.6 m1sel + 0.2 m7 + 0.2 m7g ?
w = np.zeros(len(names)); w[names.index("cand_m1sel.csv")] = .6; w[names.index("cand_m7.csv")] = .2; w[names.index("cand_m7g.csv")] = .2
print("check formula 008:", round(predict_score(w, S, D), 5), "(LB 0.37008)")
i8, i11 = names.index("008_OWN3_holdoutw.csv"), names.index("011_OWN6_v3_zr365.csv")
t, sc = two_way(S[i8], S[i11], D[i8, i11]); print(f"008+011: weight 011 = {t:.3f}  -> {sc:.5f}")
w, sc = optimal_weights(S, D)
print(f"optimal over all {len(names)} own files: {sc:.5f}")
for n, x in zip(names, w):
    if x > 1e-3: print(f"  {x:.3f}  {n}")
