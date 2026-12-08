"""Leave-one-out over pub3 anchors: how much of the joint-fit gain each file carries (a wrongly scored file
far from all others shows up as a large single-file gain)."""
import sys, math
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT/"src")); sys.path.insert(0, str(ROOT/"experiments"))
sys.stdout.reconfigure(encoding="utf-8")
import pub_sens as ps        # reuses its loaded data and run()
pub3 = pd.read_csv(ROOT/"logs/external_scores_pub3.csv")[["file", "lb"]]
base = pd.concat([ps.base, ps.pub])
b0 = ps.run(base, -0.3, 1.5)[0]; full = ps.run(pd.concat([base, pub3]), -0.3, 1.5)[0]
print(f"without pub3 {b0:.5f}   with all pub3 {full:.5f}")
for i, r in pub3.iterrows():
    only = ps.run(pd.concat([base, pub3.iloc[[i]]]), -0.3, 1.5)[0]
    drop = ps.run(pd.concat([base, pub3.drop(i)]), -0.3, 1.5)[0]
    print(f"{r.lb:.5f} alone-gain {b0-only:+.5f}  drop-loss {drop-full:+.5f}  {r.file}")
