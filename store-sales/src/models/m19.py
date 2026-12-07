"""M19 - deep learning model: two-stage, M13 structural effects + M14 per-series gated MLP.

Same stage 1 as M17 (panel-factor network -> calendar / weekday / holiday / promotion effects E).
Stage 2 is the M14 per-series row network (instead of M17's store-level M11 network) on the
statistics of the de-seasonalised series r = log1p(sales) - E, with base x0 = mean_28(r) + E[target].
Targets are raw log1p sales.

Usage: .venv/bin/python -I src/models/m19.py <window> [--seeds 0,1] [--n 400000] [--steps 20000] [--hurdle]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "models"))
import m14  # noqa: E402
from m11 import H, NS  # noqa: E402
from m17 import ResidHistory, stage1  # noqa: E402


class Resid19(ResidHistory):
    def training(self, rng, n, span=1000, recent=290, recent_frac=0.48, lo_min=800):
        lo = max(lo_min, self.cut - span)
        t = rng.integers(lo, self.cut, n)
        r = rng.random(n) < recent_frac
        t[r] = rng.integers(max(lo, self.cut - recent), self.cut, r.sum())
        o = t - rng.integers(H, size=n)
        s = rng.integers(NS, size=n)
        keep = self.opened[t, s]
        o, t, s = o[keep], t[keep], s[keep]
        x, ctx, ids = self.build(o, t, s)
        return x, ctx, ids, self.raw_log[t, s], self.valid[t, s].astype(np.float32)


def make_history(s1seeds):
    def factory(d, P, cut, hurdle=True):
        E = stage1(d, P, cut, seeds=tuple(range(s1seeds)))
        print(f"  stage 1 done; E sd {E[-H:].std():.3f}", flush=True)
        return Resid19(d, P, cut, E)
    return factory


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("window")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--n", type=int, default=400000)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--s1seeds", type=int, default=4)
    ap.add_argument("--name", default="m19")
    ap.add_argument("--hurdle", action="store_true")
    a = ap.parse_args()
    m14.History = make_history(a.s1seeds)
    m14.run(a.window, tuple(int(s) for s in a.seeds.split(",")), a.n, a.steps, name=a.name, hurdle=a.hurdle)
