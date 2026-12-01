"""Compare panel v2 vs v3 and zero-rule variants on holdouts A, T1. Run once per PANEL_VERSION."""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src" / "models")]
import m1, m7
v = os.environ.get("PANEL_VERSION", "v2")
for w in ("A", "T1"):
    m1.run(w, name=f"m1_{v}")
    m7.run(w, 500, 31, name=f"m7_{v}", seeds=(0, 1, 2))
    m7.run(w, 800, 127, name=f"m7g_{v}", group="all", min_leaf=100, seeds=(0, 1, 2))
print("done", v, flush=True)
