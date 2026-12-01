import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "src" / "models"))
import m1, m7
m1.run("test", seeds=tuple(range(8)), rounds=800, name="m1sel_v3", p16="sel")
print("m1 done", flush=True)
m7.run("test", 500, 31, name="m7_v3", seeds=(0, 1, 2), p16="d23")
print("m7 done", flush=True)
m7.run("test", 800, 127, name="m7g_v3", group="all", min_leaf=100, seeds=tuple(range(8)), p16="d23")
print("all done", flush=True)
