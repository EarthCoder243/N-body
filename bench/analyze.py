#!/usr/bin/env python3
"""Speedup, Amdahl and Gustafson fits from a sweep CSV. Usage: bench/analyze.py bench/results/strong_swarm.csv
Writes <csv>.summary.csv and <csv>.png (needs numpy, matplotlib, scipy)."""
import sys, csv, collections
import numpy as np
from scipy.optimize import curve_fit
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

path = sys.argv[1]
rows = list(csv.DictReader(open(path)))
by = collections.defaultdict(list)
for r in rows:
    by[int(r["ranks"])].append(r)
ranks = sorted(by)
mean = lambda k, rs: float(np.mean([float(x[k]) for x in by[rs]]))
std = lambda k, rs: float(np.std([float(x[k]) for x in by[rs]]))
t = {r: mean("step_ms", r) for r in ranks}
speedup = {r: t[ranks[0]] / t[r] * ranks[0] for r in ranks}

amdahl = lambda p, s: 1.0 / (s + (1 - s) / p)
(s_fit,), _ = curve_fit(amdahl, ranks, [speedup[r] for r in ranks], p0=[0.1], bounds=(0, 1))
with open(path + ".summary.csv", "w") as f:
    f.write("ranks,step_ms,std_ms,speedup,efficiency,comm_ms,compute_ms,gflops\n")
    for r in ranks:
        f.write(f"{r},{t[r]:.3f},{std('step_ms', r):.3f},{speedup[r]:.3f},{speedup[r]/r:.3f},"
                f"{mean('comm_ms', r):.3f},{mean('compute_ms', r):.3f},{mean('gflops', r):.2f}\n")
print(f"Amdahl serial fraction s = {s_fit:.4f}  (max speedup {1/s_fit:.1f}x)")
print(f"Gustafson scaled speedup at p={ranks[-1]}: {ranks[-1] - s_fit*(ranks[-1]-1):.2f}")

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(ranks, [speedup[r] for r in ranks], "o-", label="measured")
xs = np.linspace(1, max(ranks), 50)
ax[0].plot(xs, amdahl(xs, s_fit), "--", label=f"Amdahl s={s_fit:.3f}")
ax[0].plot(xs, xs, ":", label="ideal"); ax[0].set_xlabel("ranks"); ax[0].set_ylabel("speedup"); ax[0].legend()
ax[1].bar([str(r) for r in ranks], [mean("compute_ms", r) for r in ranks], label="compute")
ax[1].bar([str(r) for r in ranks], [mean("comm_ms", r) for r in ranks],
          bottom=[mean("compute_ms", r) for r in ranks], label="comm")
ax[1].set_xlabel("ranks"); ax[1].set_ylabel("ms/step"); ax[1].legend()
plt.tight_layout(); plt.savefig(path + ".png", dpi=150)
