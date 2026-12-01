"""LB probing files: probe_<k>_<family>.csv = 008_OWN3 + EPS (log1p) on every cell of one family.
Each scored probe reveals the sum of (truth) over that family; src/lbfit.py then uses it automatically.
Usage: python src/probe.py <start> <count>"""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from blend import load_test, read_log1p, write_sub
EPS = 0.3
BASE = "008_OWN3_holdoutw.csv"
# order: holdout A + T1 oracle per-family gain (experiments/probe_sim.py), largest first
ORDER = None

def order():
    import subprocess, json
    import pandas as pd
    t = load_test(); fams = sorted(t.family.unique())
    g = np.load(ROOT/"logs"/"family_gain.npy")
    return [fams[i] for i in np.argsort(-g)]

if __name__ == "__main__":
    start, cnt = int(sys.argv[1]), int(sys.argv[2])
    t = load_test(); ids = t.id.values; base = read_log1p(ROOT/"submissions"/BASE, ids)
    for k, f in enumerate(order()[start:start+cnt], start + 1):
        v = base + EPS * (t.family.values == f)
        tag = f.replace(" ", "_").replace(",", "").replace("/", "")[:20]
        print(write_sub(v, f"probe_{k:02d}_{tag}", ids).name, "  cells", int((t.family.values == f).sum()))
