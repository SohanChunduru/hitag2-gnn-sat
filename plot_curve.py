"""Learning-curve figure for Experiment A.
Run from the repo root after (or during) training:
    python plot_curve.py                      # reads train_A.log, results/gh_val22_summary.csv
Writes fig_learning_curve.png. Iterations whose log line was garbled by stray warnings are skipped.
"""
import re
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

log = open("train_A.log", errors="ignore").read()

def curve(split):
    pts = []
    for m in re.finditer(rf"Solver metrics at iteration (\d+) \({split}\):", log):
        tail = log[m.end(): m.end() + 400]
        v = re.search(rf"{split}/decisions:\s*([0-9]+\.?[0-9]*)", tail)
        if v:
            pts.append((int(m.group(1)), float(v.group(1))))
    return pts

val, train = curve("val"), curve("train")
base = pd.read_csv("results/gh_val22_summary.csv", index_col=0)["mean_decisions"]

fig, ax = plt.subplots(figsize=(6, 3.8))
ax.plot(*zip(*val), marker="o", ms=3, lw=1.5, label="learned policy (val, mean decisions)")
ax.axhline(base["plain"], color="gray", ls="--", lw=1.2, label="plain Glucose")
ax.axhline(base["degree"], color="tab:orange", ls="--", lw=1.2, label="degree heuristic")
ax.set_xlabel("GRPO iteration")
ax.set_ylabel("mean decisions on 100 CRYPTO(22) validation formulas")
ax.set_yscale("log")
ax.legend(frameon=False, fontsize=8)
ax.set_title("RLAF on HiTag2 (scaled-down run)")
fig.tight_layout()
fig.savefig("fig_learning_curve.png", dpi=200)
print(f"{len(val)} validation points; wrote fig_learning_curve.png")
