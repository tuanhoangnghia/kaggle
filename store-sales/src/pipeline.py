"""One-command pipeline: train all own sub-models and write the blended submission.

Run:  .venv/Scripts/python src/pipeline.py
Output: submissions/pipeline_own.csv

Sub-models (all trained from the competition's raw data, no external prediction files):
  M1sel  direct multi-horizon LightGBM (src/models/m1.py)
  M7sel  recursive LightGBM, one model per family (src/models/m7.py)
  M7gsel recursive LightGBM, one global model (src/models/m7.py)
Data fixes inside the pipeline:
  - store-closed days -> NaN (src/panel.py)
  - 2017-08-16 promo := 2017-08-23 promo for 8 families only (p16fix mode "sel")
Blend weights are FIXED, chosen on holdout window A (not on the leaderboard).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "models"))

import m1  # noqa: E402
import m7  # noqa: E402
from blend import load_test, write_sub  # noqa: E402
from candidate import test_vector  # noqa: E402

WEIGHTS = {"m1sel": 0.6, "m7": 0.2, "m7g": 0.2}  # chosen on holdout A (2026-11-17)
# Note: M7/M7g keep the all-family day-16 fix; the selective fix helped M1 but not the
# recursive models (LB 2026-11-18: 0.37015 with m7sel/m7gsel vs 0.37008 with m7/m7g).


def main():
    # final version (2026-11-18): 8 seeds for M1sel and M7g (holdout A: 8 seeds beat 3 seeds by 0.00018)
    m1.run("test", seeds=tuple(range(8)), rounds=800, name="m1sel", p16="sel")
    m7.run("test", 500, 31, name="m7", seeds=(0, 1, 2), p16="d23")
    m7.run("test", 800, 127, name="m7g", group="all", min_leaf=100, seeds=tuple(range(8)), p16="d23")
    v = sum(w * test_vector(name) for name, w in WEIGHTS.items())
    out = write_sub(v, "pipeline_own", load_test().id.values)
    print("wrote", out)


if __name__ == "__main__":
    main()
