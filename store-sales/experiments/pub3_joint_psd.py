"""Joint PSD check: base anchors + ALL pub3 anchors together (pub3_build only checks each file vs base).
Reports min eigenvalue of the implied residual Gram, and how much dropping each pub3 file raises it."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT/"src")); sys.path.insert(0, str(ROOT/"experiments"))
sys.stdout.reconfigure(encoding="utf-8")
sys.argv = [sys.argv[0]]
import pub3_build as pb          # loads base anchors (BP, BS2), gram(), read_log1p
p3 = pd.read_csv(ROOT/"logs/external_scores_pub3.csv")
PP = np.stack([pb.read_log1p(ROOT/"submissions"/f, pb.ids) for f in p3.file], 1)
P = np.concatenate([pb.BP, PP], 1); S2 = np.concatenate([pb.BS2, p3.lb.values.astype(float)**2])
ev = np.linalg.eigvalsh(pb.gram(P, S2))[0]
print(f"joint min eig {ev:.3e} (base alone {pb.ev0:.3e}, TOL {pb.TOL})")
nb = pb.BP.shape[1]
for i, f in enumerate(p3.file):
    keep = [j for j in range(P.shape[1]) if j != nb + i]
    e = np.linalg.eigvalsh(pb.gram(P[:, keep], S2[keep]))[0]
    if e - ev > 1e-7: print(f"  drop {f}: min eig -> {e:.3e}")
