"""Experiment B: zero-training guidance heuristics for weighted Glucose on held-out CRYPTO(20).

Run from the repo root (the folder with train_rlaf.py), in the rlaf env:
    python guidance_heuristics.py                       # all 100 instances, 2 workers
    python guidance_heuristics.py --n 10 --workers 2    # quick test on 10 instances

Each heuristic produces a per-variable weight and polarity, which is passed to the weighted
Glucose through src.solving.solver.solve_cnf (same interface RLAF uses). "plain" runs the
unmodified Glucose. Metric: number of solver decisions (same as the RLAF reward).
"""
import argparse
import glob
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from pysat.formula import CNF

from src.solving.solver import solve_cnf

HEURISTICS = ["plain", "uniform", "random", "degree", "inv_degree", "long_clause_degree"]


def make_params(name, clauses, rng):
    """Return var_params of shape [num_vars, 2] = [polarity, weight], or None for plain Glucose."""
    if name == "plain":
        return None
    nv = max(abs(l) for c in clauses for l in c)
    occ = np.zeros(nv)
    occ_long = np.zeros(nv)
    for c in clauses:
        for l in c:
            occ[abs(l) - 1] += 1
            if len(c) >= 4:
                occ_long[abs(l) - 1] += 1
    occ = np.maximum(occ, 1.0)
    pol = -np.ones(nv)
    if name == "uniform":
        w = np.ones(nv)
    elif name == "random":
        w = rng.lognormal(0.0, 0.5, nv)
        pol = rng.choice([-1.0, 1.0], nv)
    elif name == "degree":
        w = occ / occ.mean()
    elif name == "inv_degree":
        w = (1.0 / occ) / (1.0 / occ).mean()
    elif name == "long_clause_degree":
        w = (1.0 + occ_long) / (1.0 + occ_long).mean()
    else:
        raise ValueError(name)
    return np.stack([pol, w], axis=1)


def run_one(args):
    path, name, cpu_lim, K, rnd_freq = args
    clauses = CNF(from_file=path).clauses
    rng = np.random.default_rng(0)
    params = make_params(name, clauses, rng)
    stats = solve_cnf(clauses, var_params=params, seed=1, solver="glucose",
                       **{"cpu-lim": cpu_lim, "K": K, "rnd-freq": rnd_freq})
    return {
        "file": os.path.basename(path),
        "heuristic": name,
        "decisions": stats.get("decisions", np.nan),
        "conflicts": stats.get("conflicts", np.nan),
        "cpu": stats.get("CPU time", np.nan),
        "result": stats.get("Result", "TIMEOUT"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="data/test/crypto/20/*.cnf")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--cpu_lim", type=int, default=120)
    ap.add_argument("--K", type=float, default=0.1)
    ap.add_argument("--rnd_freq", type=float, default=0.0)
    ap.add_argument("--out", default="results/guidance_heuristics_crypto20.csv")
    ap.add_argument("--heuristics", default=",".join(HEURISTICS),
                    help="comma-separated subset; must include plain, e.g. plain,degree,long_clause_degree")
    a = ap.parse_args()
    hs = [h for h in a.heuristics.split(",") if h in HEURISTICS]
    assert "plain" in hs, "include plain"

    files = sorted(glob.glob(a.glob))[: a.n]
    jobs = [(f, h, a.cpu_lim, a.K, a.rnd_freq) for f in files for h in hs]
    print(f"{len(files)} instances x {len(hs)} heuristics = {len(jobs)} runs")
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(run_one, jobs, chunksize=1))
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    df.to_csv(a.out, index=False)

    piv = df.pivot(index="file", columns="heuristic", values="decisions")
    cpu = df.pivot(index="file", columns="heuristic", values="cpu")
    base = piv["plain"]
    summ = pd.DataFrame({
        "mean_decisions": piv.mean(),
        "median_decisions": piv.median(),
        "median_ratio_vs_plain": (piv.div(base, axis=0)).median(),
        "median_cpu_ratio_vs_plain": (cpu.div(cpu["plain"], axis=0)).median(),
        "frac_instances_fewer_decisions": (piv.lt(base, axis=0)).mean(),
        "n_unsolved": df.groupby("heuristic")["result"].apply(lambda s: (~s.isin(["SATISFIABLE", "UNSATISFIABLE"])).sum()),
    }).loc[hs]
    print(summ.round(3).to_string())
    summ.to_csv(a.out.replace(".csv", "_summary.csv"))


if __name__ == "__main__":
    main()
