"""Turn preds/<model>/test.npy into a submission vector and measure distance to the current base.

Usage: .venv/Scripts/python src/candidate.py <model> [<model2:weight> ...]
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from blend import load_test, read_log1p, rms, two_way, write_sub  # noqa: E402
from panel import di, load  # noqa: E402

BASE_FILE = ROOT / "submissions" / "cand_m1v2.csv"
BASE_SCORE = 0.37254


def test_vector(model: str) -> np.ndarray:
    d = load()
    M = np.load(ROOT / "preds" / model / "test.npy")
    test = load_test()
    sid = {(s, f): i for i, (s, f) in enumerate(zip(d["keys"].store_nbr, d["keys"].family))}
    r = np.array([sid[(s, f)] for s, f in zip(test.store_nbr, test.family)])
    c = (test.date - test.date.min()).dt.days.values
    assert di(test.date.min()) == di("2017-08-16")
    return M[r, c].astype(float)


def report(v: np.ndarray, label: str):
    test = load_test()
    base = read_log1p(BASE_FILE, test.id.values)
    d = rms(v, base)
    print(f"{label}: d to base = {d:.4f}; mean diff (cand-base) = {np.mean(v - base):+.4f}")
    for m in (0.372, 0.376, 0.380, 0.385, 0.390, 0.400):
        t, s = two_way(BASE_SCORE, m, d)
        print(f"   if LB {m:.3f}: t*={t:.2f} -> mix {s:.5f}")
    return d


if __name__ == "__main__":
    model = sys.argv[1]
    v = test_vector(model)
    report(v, model)
    if "--write" in sys.argv:
        print(write_sub(v, f"cand_{model}"))
