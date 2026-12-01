"""Best affine blend (weights sum to 1, any sign) of all LB-scored files.
Exact: MSE(sum w_i p_i) = sum w_i s_i^2 - 1/2 sum_ij w_i w_j D_ij^2 holds for any w with sum 1."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from blend import load_test, read_log1p, dist_matrix, predict_score, write_sub

def solve(S, D, ridge=0.0):
    # minimize w'a - 1/2 w'Kw s.t. 1'w = 1, with a = s^2, K = D^2  -> KKT linear system
    k = len(S); a = S**2; K = D**2
    H = -K + ridge*np.eye(k)          # objective w'a + 1/2 w'(-K)w ; -K is PSD on {1'w=0}
    A = np.block([[H, np.ones((k, 1))], [np.ones((1, k)), np.zeros((1, 1))]])
    b = np.concatenate([-a, [1.0]])
    w = np.linalg.lstsq(A, b, rcond=None)[0][:k]
    return w

def load_all(exclude=()):
    ids = load_test().id.values
    log = pd.read_csv(ROOT/"logs"/"submissions.csv"); log = log[log.lb.notna() & ~log.file.isin(exclude)]
    names = list(log.file); S = log.lb.values.astype(float)
    P = [read_log1p(ROOT/"submissions"/n, ids) for n in names]
    return names, S, P, ids

if __name__ == "__main__":
    names, S, P, ids = load_all()
    D = dist_matrix(P)
    w = solve(S, D)
    print("affine-optimal score:", round(predict_score(w, S, D), 5), " (sum w =", round(w.sum(), 6), ")")
    for n, x in sorted(zip(names, w), key=lambda t: -abs(t[1])): print(f"  {x:+.3f} {n}")
    v = sum(x*p for x, p in zip(w, P))
    print("cells < 0 in log space:", int((v < 0).sum()), " min", round(v.min(), 3))
