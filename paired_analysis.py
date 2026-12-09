"""Paired per-instance comparison: learned policy vs degree heuristic vs plain Glucose.

Run from the repo root (rlaf env):
    python paired_analysis.py

Instances are paired by file name. Inputs (made by the earlier runs):
    runs/crypto22_med/guided_{20,15,10_sub}.csv   learned policy, per instance
    runs/eval_plain_{20,15,10_sub}/solver_stats.csv   plain Glucose, per instance (repo evaluator)
    results/gh_crypto{20,15,10}.csv               plain/degree/..., per instance (guidance_heuristics.py)
Outputs: results/paired_summary.csv and fig_paired.png
"""
import glob
import math
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SETS = [("CRYPTO(20)", "20", "crypto20"), ("CRYPTO(15)", "15", "crypto15"), ("CRYPTO(10), 8 inst.", "10_sub", "crypto10")]
ROOT = os.environ.get("ROOT", ".")


def p(*a):
    return os.path.join(ROOT, *a)


def decisions(df, what):
    for c in ("decisions", "Decisions"):
        if c in df.columns:
            return df[c].to_numpy(dtype=float)
    sys.exit(f"[{what}] no 'decisions' column. Columns are: {list(df.columns)}")


def sign_test_p(wins, n):
    """Two-sided exact binomial sign test against 50/50 (ties dropped by caller)."""
    if n == 0:
        return float("nan")
    k = max(wins, n - wins)
    tail = sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def boot_ci(x, reps=5000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    means = [np.exp(np.mean(np.log(rng.choice(x, len(x))))) for _ in range(reps)]
    return np.percentile(means, [2.5, 97.5])


rows, ratios = [], {}
for label, d, g in SETS:
    gh = pd.read_csv(p("results", f"gh_{g}.csv"))
    piv = gh.pivot(index="file", columns="heuristic", values="decisions").sort_index()
    base_eval = pd.read_csv(p("runs", f"eval_plain_{d}", "solver_stats.csv"))
    guided = pd.read_csv(p("runs", "crypto22_med", f"guided_{d}.csv"))

    # Pair instances by file name (the repo's evaluator does not write instances in sorted order).
    def by_name(df, what):
        if "file" not in df.columns:
            sys.exit(f"[{what}] needs a 'file' column; columns are {list(df.columns)}")
        out = pd.Series(decisions(df, what), index=df["file"].map(lambda f: os.path.basename(str(f))))
        if out.index.duplicated().any():
            sys.exit(f"[{what}] duplicate file names")
        return out

    s_plain_e = by_name(base_eval, f"plain {d}")
    s_learned = by_name(guided, f"guided {d}")
    s_plain_h = piv["plain"]
    s_plain_h.index = s_plain_h.index.map(lambda f: os.path.basename(str(f)))
    common = s_plain_h.index
    if set(common) != set(s_plain_e.index) or set(common) != set(s_learned.index):
        sys.exit(f"[{label}] the three runs cover different instances "
                 f"({len(common)}, {len(s_plain_e)}, {len(s_learned)}); check the file names")
    # Consistency check: both plain runs must agree per instance (same solver settings and seed).
    if not np.allclose(s_plain_e.loc[common].to_numpy(), s_plain_h.loc[common].to_numpy()):
        sys.exit(f"[{label}] plain decisions from the two scripts disagree per instance: "
                 f"different solver settings?")
    plain = s_plain_h.loc[common].to_numpy(dtype=float)
    learned = s_learned.loc[common].to_numpy(dtype=float)
    piv.index = piv.index.map(lambda f: os.path.basename(str(f)))
    degree = piv.loc[common, "degree"].to_numpy(dtype=float)
    r_lp, r_dp, r_ld = learned / plain, degree / plain, learned / degree
    ratios[label] = (r_lp, r_dp)
    wins = int((learned < degree).sum()); losses = int((learned > degree).sum())
    lo, hi = boot_ci(r_ld)
    rows.append(dict(
        test_set=label, n=len(plain),
        mean_plain=plain.mean(), mean_degree=degree.mean(), mean_learned=learned.mean(),
        median_ratio_learned_vs_plain=np.median(r_lp), median_ratio_degree_vs_plain=np.median(r_dp),
        frac_learned_beats_plain=(learned < plain).mean(),
        geomean_ratio_learned_vs_degree=float(np.exp(np.mean(np.log(r_ld)))),
        ci95_lo=lo, ci95_hi=hi,
        learned_wins_vs_degree=wins, learned_losses_vs_degree=losses,
        sign_test_p=sign_test_p(wins, wins + losses),
    ))

out = pd.DataFrame(rows)
os.makedirs(p("results"), exist_ok=True)
out.to_csv(p("results", "paired_summary.csv"), index=False)
with pd.option_context("display.width", 250, "display.max_columns", 30):
    print(out.round(3).to_string(index=False))

# Figure: per-instance decisions relative to plain Glucose (lower is better)
fig, ax = plt.subplots(figsize=(6.2, 3.8))
labels = list(ratios)
pos = np.arange(len(labels))
w = 0.34
b1 = ax.boxplot([ratios[l][1] for l in labels], positions=pos - w / 2, widths=w * 0.85, patch_artist=True, showfliers=True)
b2 = ax.boxplot([ratios[l][0] for l in labels], positions=pos + w / 2, widths=w * 0.85, patch_artist=True, showfliers=True)
for b, c in ((b1, "#e08a2c"), (b2, "#2c6fbb")):
    for box in b["boxes"]:
        box.set(facecolor=c, alpha=0.8)
    for m in b["medians"]:
        m.set(color="black")
ax.axhline(1.0, color="gray", ls="--", lw=1)
ax.set_xticks(pos); ax.set_xticklabels(labels, fontsize=8)
ax.set_yscale("log")
ax.set_ylabel("decisions / plain Glucose decisions")
ax.set_title("Per-instance reduction in decisions (lower is better)", fontsize=10)
ax.legend([b1["boxes"][0], b2["boxes"][0]], ["degree heuristic", "learned policy"], frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(p("fig_paired.png"), dpi=200)
print("wrote fig_paired.png and results/paired_summary.csv")
