"""Graph k-coloring evaluation pipeline.

Contract: algo(adj, k) -> list of ints in range(k), or None if no coloring was found.
(adj[v] = neighbors of v, nodes 0..n-1, undirected.) Algorithms must not import networkx.

    python input_eval.py [sanity|quality|scaling|brute|app|viz|all]

sanity   fixed k on graphs with known chi: k=chi must succeed, k=chi-1 must not   -> correctness
quality  smallest k each algorithm reaches (binary search on k) + time at that k   -> quality vs time
scaling  runtime vs n in an easy and a tight regime, log-log slope = empirical exponent
brute    largest worst-case instance brute force finishes
app      quality + time on real DIMACS instances in data/*.col (register allocation, school timetabling)
viz      small graphs: input | each algorithm's result (strength/weakness pictures)
Results go to results/*.csv and results/*.png (pictures to viz/).
"""
import csv
import importlib
import itertools
import multiprocessing as mp
import os
import sys
import time

import numpy as np

from graphs import app_suite, build_suite, build_viz_suite, complete, gnp, planted

TEAM = ["backtrack", "welsh_powell", "dsatur", "tabucol"]   # module X must expose a function X(adj, k)


# ---------------- core helpers ----------------

def to_adj(G):
    return [sorted(G[v]) for v in range(G.number_of_nodes())]


def greedy_count(adj):
    """Colors used by index-order greedy: a cheap upper bound on chi."""
    col = [-1] * len(adj)
    for v, nb in enumerate(adj):
        used = {col[u] for u in nb}
        col[v] = next(c for c in itertools.count() if c not in used)
    return max(col) + 1 if col else 0


def check_coloring(adj, colors, k):
    if not isinstance(colors, (list, tuple)) or len(colors) != len(adj):
        return False
    if any(not isinstance(c, int) or isinstance(c, bool) or not 0 <= c < k for c in colors):
        return False
    return all(colors[u] != colors[v] for u, nb in enumerate(adj) for v in nb)


def _timed_call(algo, adj, k):
    sys.setrecursionlimit(10000)
    t = time.perf_counter()
    colors = algo(adj, k)
    return colors, time.perf_counter() - t


def run_one(algo, adj, k, timeout=10):
    """Run algo in a killable worker process. Returns (status, seconds, colors);
    status in OK | NONE | INVALID | TIMEOUT | ERROR. (Tabucol's own time_limit must be < timeout.)"""
    fresh = [list(nb) for nb in adj]
    ctx = mp.get_context("fork" if "fork" in mp.get_all_start_methods() else None)
    with ctx.Pool(1) as pool:
        r = pool.apply_async(_timed_call, (algo, fresh, k))
        try:
            colors, t = r.get(timeout=timeout)
        except mp.TimeoutError:
            return "TIMEOUT", float(timeout), None
        except Exception as e:
            print(f"    [ERROR {type(e).__name__}: {e}]")
            return "ERROR", 0.0, None
    if colors is None:
        return "NONE", t, None
    return ("OK" if check_coloring(adj, colors, k) else "INVALID"), t, colors


def save_csv(rows, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# ---------------- baselines + registry ----------------

def greedy(adj, k):
    col = [-1] * len(adj)
    for v, nb in enumerate(adj):
        used = {col[u] for u in nb}
        c = next((c for c in range(k) if c not in used), None)
        if c is None:
            return None
        col[v] = c
    return col


def brute_force(adj, k):
    """All k^n assignments. Exact, but only feasible for tiny n."""
    edges = [(u, v) for u, nb in enumerate(adj) for v in nb if u < v]
    for cols in itertools.product(range(k), repeat=len(adj)):
        if all(cols[u] != cols[v] for u, v in edges):
            return list(cols)
    return None


def load_algorithms():
    algos = {"greedy": greedy}
    algos = {}
    for name in TEAM:
        try:
            algos[name] = getattr(importlib.import_module(name), name)
        except (ImportError, AttributeError) as e:
            print(f"[skip {name}: {e}]")
    return algos


# ---------------- 1. sanity: correctness on known chi ----------------

def test_ks(G):
    """[(k, expected)] expected: True = exists, False = impossible, None = unknown."""
    best = G.graph["best_known"]
    if best is None:
        return []
    return [(best, True), (best - 1, False if G.graph["exact"] else None)]


def evaluate(algorithms, suite, timeout=10, out="results/sanity.csv"):
    rows = []
    print(f"{'graph':<20}{'n':>6}{'m':>8}{'k':>4}{'expect':>7}  {'algo':<14}{'result':>8}{'time':>8}")
    for name, G in suite:
        adj = to_adj(G)
        for k, exp in test_ks(G):
            for an, a in algorithms.items():
                st, t, _ = run_one(a, adj, k, timeout)
                flag = ("BUG" if st == "INVALID" or (exp is False and st == "OK")
                        else "missed" if exp and st in ("NONE", "TIMEOUT") else "")
                e = {True: "SAT", False: "UNSAT", None: "?"}[exp]
                print(f"{name:<20}{len(adj):>6}{G.number_of_edges():>8}{k:>4}{e:>7}  {an:<14}{st:>8}{t:>8.3f}  {flag}")
                rows.append(dict(graph=name, n=len(adj), m=G.number_of_edges(), k=k, expect=e,
                                 algo=an, status=st, time=round(t, 4), flag=flag))
    save_csv(rows, out)
    return rows


# ---------------- 2. quality: smallest k reached ----------------

def min_k(algo, adj, timeout=10):
    """Binary search on k, from 1 to greedy's count. Constructive heuristics are monotone in k; for
    Tabucol 'fail' means 'gave up'. Returns (smallest k solved, seconds of that run) or (None, None)."""
    lo, hi, best, t_best = 1, greedy_count(adj), None, None
    while lo <= hi:
        k = (lo + hi) // 2
        st, t, colors = run_one(algo, adj, k, timeout)
        if st == "OK":
            best, t_best = len(set(colors)), t
            hi = best - 1
        else:
            lo = k + 1
    return best, t_best


def quality(algorithms, suite, timeout=10, out="results/quality.csv"):
    rows = []
    for name, G in suite:
        adj = to_adj(G)
        row = dict(graph=name, n=len(adj), m=G.number_of_edges(), best_known=G.graph["best_known"])
        for an, a in algorithms.items():
            k, t = min_k(a, adj, timeout)
            row[f"{an}_k"], row[f"{an}_s"] = k, None if t is None else round(t, 4)
        rows.append(row)
        cells = "  ".join(f"{an}={row[an + '_k']}@{row[an + '_s']}s" for an in algorithms)
        print(f"{name:<20} n={row['n']:<5} best={row['best_known'] or '?':<3} {cells}")
    save_csv(rows, out)
    return rows


# ---------------- 3. scaling: runtime vs n ----------------

REGIMES = {   # name -> n -> (adj, k)
    # loose k: every heuristic succeeds, measures pure algorithm cost (sparse G(n,p), avg degree 10)
    "easy": lambda n: (lambda a: (a, greedy_count(a)))(to_adj(gnp(n, 10 / n, 0))),
    # tight k: planted 10-coloring, dense (p=0.3) -> measures search difficulty
    "tight": lambda n: (to_adj(planted(n, 10, 0.3, 0)), 10),
}


def scaling(algorithms, sizes=(100, 200, 400, 800, 1600), timeout=10, out="results"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = []
    for regime, make in REGIMES.items():
        dead, T = set(), {an: [] for an in algorithms}
        for n in sizes:
            adj, k = make(n)
            for an, a in algorithms.items():
                if an in dead:                      # timed out at a smaller n: don't retry
                    st, t = "SKIP", None
                else:
                    st, t, _ = run_one(a, adj, k, timeout)
                    if st == "TIMEOUT":
                        dead.add(an)
                    if st == "OK":
                        T[an].append((n, t))
                print(f"{regime:<6} n={n:<5} k={k:<4} {an:<14}{st:>8}  {'' if t is None else f'{t:.3f}s'}")
                rows.append(dict(regime=regime, n=n, m=sum(map(len, adj)) // 2, k=k, algo=an,
                                 status=st, time=None if t is None else round(t, 4)))
        fig, ax = plt.subplots(figsize=(6, 4))
        for an, pts in T.items():
            if not pts:
                continue
            ns, ts = zip(*pts)
            ax.loglog(ns, np.maximum(ts, 1e-4), "o-", label=an)
            if len(pts) >= 3:
                s = np.polyfit(np.log(ns), np.log(np.maximum(ts, 1e-4)), 1)[0]
                print(f"  [{regime}] {an}: time ~ n^{s:.2f}")
        ax.set(xlabel="n", ylabel="seconds", title=f"Runtime vs n ({regime} regime)")
        ax.legend()
        ax.grid(True, which="both", alpha=0.3)
        os.makedirs(out, exist_ok=True)
        fig.tight_layout()
        fig.savefig(f"{out}/scaling_{regime}.png", dpi=150)
        plt.close(fig)
    save_csv(rows, f"{out}/scaling.csv")
    return rows


# ---------------- 4. brute-force limit ----------------

def brute_limit(timeout=10):
    """Worst case for brute force: K_n with k=n-1 (UNSAT, must scan all (n-1)^n assignments)."""
    for n in range(3, 30):
        st, t, _ = run_one(brute_force, to_adj(complete(n)), n - 1, timeout)
        print(f"brute_force K_{n}, k={n - 1}: {st} {t:.2f}s")
        if st == "TIMEOUT":
            return n - 1


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    algos = load_algorithms()
    if cmd in ("sanity", "all"):
        evaluate(algos, build_suite(42))
    if cmd in ("quality", "all"):
        quality(algos, build_suite(42))
    if cmd in ("scaling", "all"):
        scaling(algos)
    if cmd in ("brute", "all"):
        brute_limit()
    if cmd in ("app", "all"):
        quality(algos, app_suite(), out="results/app_quality.csv")
    if cmd in ("viz", "all"):
        import viz
        for _, G in build_viz_suite():
            print("saved", viz.visualize(G, algos))
