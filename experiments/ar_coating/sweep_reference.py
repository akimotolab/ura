"""Exhaustive reference sweep for the AR-coating benchmark.

For every material stack c in {0..K-1}^N, estimate Phi(c) = min_d R(c, d) with
ura.fidelity_oracles.ar_coating_oracle (multi-start L-BFGS-B, analytic
gradient) and append `c_0..c_{N-1}, phi, d_0..d_{N-1}` to a CSV.  Resumable:
stacks already in the CSV are skipped.

    uv run python sweep_reference.py --out reference_5x5.csv --workers 40
"""

import argparse
import csv
import itertools
import os
from multiprocessing import Pool

import numpy as np

from ura.benchmarks.ar_coating import ARCoating
from ura.fidelity_oracles import ar_coating_oracle

ORACLE = None


def _init(n_starts, problem_kw):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    global ORACLE
    ORACLE = ar_coating_oracle(n_starts=n_starts, **problem_kw)


def _solve(c):
    phi, d = ORACLE.solve(c)
    return c, phi, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--n-starts", type=int, default=1024)
    ap.add_argument("--n-layers", type=int, default=5)
    a = ap.parse_args()

    problem_kw = {"n_layers": a.n_layers}
    p = ARCoating(**problem_kw)
    N, K = p.n_layers, p.K
    done = set()
    if os.path.exists(a.out):
        with open(a.out) as f:
            for row in csv.DictReader(f):
                done.add(tuple(int(row[f"c_{i}"]) for i in range(N)))
    todo = [c for c in itertools.product(range(K), repeat=N) if c not in done]
    print(f"{len(done)} done, {len(todo)} to go, materials={p.materials}", flush=True)

    new = not os.path.exists(a.out)
    with open(a.out, "a", newline="") as f, Pool(a.workers, _init, (a.n_starts, problem_kw)) as pool:
        w = csv.writer(f)
        if new:
            w.writerow([f"c_{i}" for i in range(N)] + ["phi"] + [f"d_{i}" for i in range(N)])
        for k, (c, phi, d) in enumerate(pool.imap_unordered(_solve, todo, chunksize=1), 1):
            w.writerow([*c, f"{phi:.12g}", *(f"{v:.6f}" for v in np.asarray(d))])
            if k % 50 == 0:
                f.flush()
                print(f"{k}/{len(todo)}", flush=True)
    print("finished", flush=True)


if __name__ == "__main__":
    main()
