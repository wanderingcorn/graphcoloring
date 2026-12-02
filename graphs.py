"""Test-graph generators. Every graph carries G.graph = {name, best_known, exact}.
exact=True -> best_known is the chromatic number (best_known-1 colors is impossible).
Nodes are always the ints 0..n-1. Labels are randomly permuted so ids leak no structure;
the one exception is crown, whose a0,b0,a1,b1,... order is the point of that graph."""
import glob
import itertools
import math
import os

import networkx as nx
import numpy as np


def _tag(G, name, best=None, exact=False, **extra):
    G.graph.update(name=name, best_known=best, exact=exact, **extra)
    return G


def _shuffle(G, seed=0, pos=None):
    """Randomly relabel nodes 0..n-1 so labels carry no structure (hidden groups, grid rows, ring order...).
    pos = drawing coordinates {old label: (x, y)}, kept in G.graph['pos'] for viz."""
    perm = dict(zip(G.nodes, np.random.default_rng(seed).permutation(len(G)).tolist()))
    H = nx.relabel_nodes(G, perm)
    if pos is not None:
        H.graph["pos"] = {perm[v]: p for v, p in pos.items()}
    return H


# ---------------- random families (chi unknown / upper bound only) ----------------

def gnp(n, p, seed):
    """Erdos-Renyi G(n,p): each pair is an edge with prob. p. Unstructured; p sets density."""
    return _tag(nx.gnp_random_graph(n, p, seed=seed), f"gnp_n{n}_p{p}")


def regular(n, d, seed):
    """Random d-regular graph: all degrees equal, so degree-ordering heuristics (Welsh-Powell) get no signal."""
    return _tag(nx.random_regular_graph(d, n, seed=seed), f"regular_n{n}_d{d}")


def geometric(n, avg_deg, seed):
    """Unit-disk graph: random points in [0,1]^2, edge if closer than r. Models frequency assignment
    (nearby transmitters conflict); many local cliques."""
    r = math.sqrt(avg_deg / (math.pi * n))
    return _tag(nx.random_geometric_graph(n, r, seed=seed), f"geo_n{n}_deg{avg_deg}")


def planted(n, k, p, seed):
    """k hidden groups; edges only BETWEEN groups, prob. p. A k-coloring is guaranteed (upper bound).
    Labels are shuffled, so the group is not readable from the node id."""
    A = np.triu(np.random.default_rng(seed).random((n, n)) < p, 1)
    g = np.arange(n) % k
    A &= g[:, None] != g[None, :]
    return _tag(_shuffle(nx.from_numpy_array(A.astype(np.int8)), seed), f"planted_n{n}_k{k}", best=k)


# ---------------- structured families (chi known) ----------------

def complete(n):
    """K_n: needs n colors. Sanity check; also the worst case for brute force at k=n-1."""
    return _tag(nx.complete_graph(n), f"complete_{n}", n, True)


def cycle(n):
    """Ring: 2 colors if n even, 3 if odd."""
    G = nx.cycle_graph(n)
    return _tag(_shuffle(G, 0, nx.circular_layout(G)), f"cycle_{'even' if n % 2 == 0 else 'odd'}_{n}", 2 + n % 2, True)


def grid(rows, cols):
    """Chessboard grid: bipartite, 2 colors."""
    G = nx.convert_node_labels_to_integers(nx.grid_2d_graph(rows, cols))
    return _tag(_shuffle(G, 0, {v: (v % cols, -(v // cols)) for v in G}), f"grid_{rows}x{cols}", 2, True)


def crown(n):
    """a_i=2i, b_i=2i+1, edge a_i-b_j for i!=j. Bipartite (2 colors) but index-order greedy needs n:
    the trap for order-dependent heuristics."""
    G = nx.Graph()
    G.add_nodes_from(range(2 * n))
    G.add_edges_from((2 * i, 2 * j + 1) for i, j in itertools.permutations(range(n), 2))
    return _tag(G, f"crown_{n}", 2, True)


def mycielski(k):
    """Triangle-free yet chi = k: few edges does not mean few colors."""
    G = nx.convert_node_labels_to_integers(nx.mycielski_graph(k))
    return _tag(_shuffle(G), f"mycielski_{k}", k, True)


# ---------------- real-world instances (DIMACS .col files in data/) ----------------

APPS = {  # application each instance family stands for
    "register allocation": ("fpsol2", "inithx", "mulsol", "zeroin"),
    "school timetabling": ("school1",),
}
KNOWN = {  # best known number of colors (from the DIMACS/COLOR page; verify against it)
    "fpsol2.i.1": 65, "fpsol2.i.2": 30, "fpsol2.i.3": 30, "inithx.i.1": 54, "inithx.i.2": 31, "inithx.i.3": 31,
    "mulsol.i.1": 49, "mulsol.i.2": 31, "mulsol.i.3": 31, "mulsol.i.4": 31, "mulsol.i.5": 31,
    "zeroin.i.1": 49, "zeroin.i.2": 30, "zeroin.i.3": 30, "school1": 14, "school1_nsh": 14,
}


def load_dimacs(path):
    """DIMACS .col: 'p edge n m' then 'e u v' (1-indexed). Self-loops/duplicates dropped."""
    G = nx.Graph()
    for line in open(path):
        t = line.split()
        if t[:1] == ["p"]:
            G.add_nodes_from(range(int(t[2])))
        elif t[:1] == ["e"] and t[1] != t[2]:
            G.add_edge(int(t[1]) - 1, int(t[2]) - 1)
    name = os.path.basename(path)[:-len(".col")]
    return _tag(G, name, KNOWN.get(name), application=next((a for a, p in APPS.items() if name.startswith(p)), "other"))


def app_suite(data="data"):
    """Application instances found in data/*.col, only those belonging to APPS."""
    files = sorted(glob.glob(os.path.join(data, "*.col")))
    if not files:
        print(f"[no .col files in {data}/ - download from the DIMACS/COLOR instances page]")
    suite = [load_dimacs(f) for f in files]
    return [(G.graph["name"], G) for G in suite if G.graph["application"] != "other"]


# ---------------- suites ----------------

def build_suite(seed=0):
    """[(name, graph)] used for the numbers tables. Same seed -> same graphs."""
    suite = [complete(20), cycle(100), cycle(101), grid(30, 30), crown(50), mycielski(6)]
    suite += [gnp(n, p, seed) for n in (100, 500, 1000) for p in (0.05, 0.3, 0.7)]
    suite += [regular(500, 10, seed), regular(500, 100, seed), geometric(500, 8, seed), geometric(1000, 30, seed)]
    # suite += [planted(n, k, 0.3, seed) for n in (100, 500, 1000) for k in (5, 20)]
    planted_configs = [(100, 5, 0.3), (100, 20, 0.75), (500, 5, 0.3), (500, 20, 0.3), (1000, 5, 0.3), (1000, 20, 0.3)]
    suite += [planted(n, k, p, seed) for n, k, p in planted_configs]
    return [(G.graph["name"], G) for G in suite]


def build_viz_suite(seed=42):
    """Small graphs, readable when drawn."""
    suite = [complete(8), cycle(11), grid(6, 8), crown(6), mycielski(4), mycielski(5),
             gnp(30, 0.15, seed), planted(30, 4, 0.25, seed), geometric(40, 5, seed)]
    return [(G.graph["name"], G) for G in suite]
