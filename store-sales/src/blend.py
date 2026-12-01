"""Blend tools: exact LB-score formula for log-space mixtures (PLAN.md section 3).

MSE(sum w_i p_i) = sum w_i s_i^2 - 1/2 sum_ij w_i w_j D_ij^2,   sum w = 1.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SUBS = ROOT / "submissions"
LOG = ROOT / "logs" / "submissions.csv"


def load_test() -> pd.DataFrame:
    return pd.read_csv(RAW / "test.csv", parse_dates=["date"])


def read_log1p(path, test_ids=None) -> np.ndarray:
    """Return log1p(sales) aligned to test.csv id order."""
    df = pd.read_csv(path)
    if test_ids is None:
        test_ids = load_test().id.values
    s = df.set_index("id").sales.reindex(test_ids)
    assert s.notna().all(), f"{path}: missing ids"
    return np.log1p(np.clip(s.values.astype(float), 0, None))


def write_sub(lp: np.ndarray, name: str, test_ids=None) -> Path:
    if test_ids is None:
        test_ids = load_test().id.values
    SUBS.mkdir(parents=True, exist_ok=True)
    out = SUBS / f"{name}.csv"
    sales = np.clip(np.expm1(lp), 0, None)
    pd.DataFrame({"id": test_ids, "sales": sales}).to_csv(out, index=False)
    return out


def rms(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def dist_matrix(preds: list[np.ndarray]) -> np.ndarray:
    k = len(preds)
    D = np.zeros((k, k))
    for i in range(k):
        for j in range(i + 1, k):
            D[i, j] = D[j, i] = rms(preds[i], preds[j])
    return D


def blend_mse(w, scores, D) -> float:
    w = np.asarray(w, float)
    s2 = np.asarray(scores, float) ** 2
    return float(w @ s2 - 0.5 * w @ (D ** 2) @ w)


def predict_score(w, scores, D) -> float:
    return float(np.sqrt(max(blend_mse(w, scores, D), 0.0)))


def two_way(sa: float, sm: float, d: float):
    """Optimal t (weight on M) between A and M, and resulting score."""
    A, M = sa ** 2, sm ** 2
    t = (A - M + d ** 2) / (2 * d ** 2)
    t = min(max(t, 0.0), 1.0)
    mse = (1 - t) * A + t * M - t * (1 - t) * d ** 2
    return t, float(np.sqrt(mse))


def optimal_weights(scores, D):
    k = len(scores)
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
    res = minimize(lambda w: blend_mse(w, scores, D), np.full(k, 1 / k),
                   bounds=[(0, 1)] * k, constraints=cons, method="SLSQP",
                   options={"ftol": 1e-14, "maxiter": 500})
    w = np.clip(res.x, 0, None)
    w /= w.sum()
    return w, predict_score(w, scores, D)


def log_submission(no: str, file: str, desc: str, predicted: float | None, lb: float | None = None):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    row = pd.DataFrame([{"no": no, "file": file, "desc": desc,
                         "predicted": predicted, "lb": lb,
                         "date": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")}])
    if LOG.exists():
        old = pd.read_csv(LOG)
        old = old[old.no != no]
        row = pd.concat([old, row], ignore_index=True)
    row.to_csv(LOG, index=False)
