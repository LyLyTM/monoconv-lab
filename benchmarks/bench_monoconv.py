"""Benchmarks for monoconv-lab: 15 tables, deterministic seeds.

Run:  python3 benchmarks/bench_monoconv.py
"""

import itertools
import random
import statistics as st
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from monoconv_lab.core import (  # noqa: E402
    _rooted_clique_tree, beta_value, book_graph, boundary_sizes,
    complete_graph, complete_profile_formula, components,
    core_clique_number, count_convex_sets, dp_compressed, dp_uncompressed,
    greedy_closure_profile, is_chordal, is_clique, is_concave, is_convex,
    local_search_profile, make_graph, maximal_cliques,
    monophonic_closure, oracle_profile, path_graph, path_power,
    path_scalarization_family, random_chordal, random_tree, split_graph,
    star_graph, supported_entries,
)


def table(title):
    print(f"\n=== {title} ===")


def t1_exhaustive():
    table("1. Exhaustive n<=5 (paper Table 1 replication)")
    print("n  labeled  chordal  comparisons  mismatches")
    total_c = total_comp = 0
    for n in range(1, 6):
        pairs = list(itertools.combinations(range(n), 2))
        chordal = comp = bad = 0
        for mask in range(1 << len(pairs)):
            adj = make_graph(n, [pairs[i] for i in range(len(pairs))
                                 if mask >> i & 1])
            if not is_chordal(adj):
                continue
            chordal += 1
            for A in (set(), set(range(n)), set(range(0, n, 2)),
                      set(range(1, n, 2))):
                for w in ([1] * n,
                          [1 if v % 2 == 0 else 0 for v in range(n)],
                          [1 if v % 2 else -1 for v in range(n)]):
                    comp += 1
                    if oracle_profile(adj, A, w) != \
                            dp_compressed(adj, A, w)[0]:
                        bad += 1
        print(f"{n}  {1 << len(pairs):7d}  {chordal:7d}  {comp:11d}  {bad}")
        total_c += chordal
        total_comp += comp
    print(f"total chordal={total_c} comparisons={total_comp}")


def t2_random_oracle():
    table("2. Random chordal: oracle vs DP (time, agreement)")
    rng = random.Random(101)
    for n in (10, 12, 14, 16):
        to = td = 0.0
        bad = 0
        for _ in range(12):
            adj = random_chordal(n, rng)
            A = {v for v in range(n) if rng.random() < 0.5}
            w = [rng.randint(-2, 3) for _ in range(n)]
            t0 = time.time(); o = oracle_profile(adj, A, w); to += time.time() - t0
            t0 = time.time(); d, _ = dp_compressed(adj, A, w); td += time.time() - t0
            bad += o != d
        print(f"n={n:2d} oracle={to:7.3f}s dp={td:7.4f}s "
              f"speedup={to / max(td, 1e-9):8.1f}x mismatches={bad}/12")


def t3_beta_invariance():
    table("3. beta = omega(non-simplicial core) = max |B_u|, any clique tree")
    rng = random.Random(103)
    bad = trials = 0
    betas = []
    for _ in range(150):
        adj = random_chordal(rng.randint(4, 14), rng,
                             p=rng.choice([0.3, 0.55, 0.85]))
        betas.append(beta_value(adj))
        for _ in range(6):
            trials += 1
            if max(boundary_sizes(adj, rng)) != beta_value(adj) or \
                    core_clique_number(adj) != beta_value(adj):
                bad += 1
    print(f"150 graphs x 6 random clique trees: violations={bad}/{trials}")
    print(f"beta distribution: min={min(betas)} mean={st.mean(betas):.2f} "
          f"max={max(betas)}")


def t4_beta_families():
    table("4. beta and clique number by family")
    rng = random.Random(107)
    fams = [("path P20", path_graph(20)), ("star S20", star_graph(20)),
            ("tree n=20", random_tree(20, rng)),
            ("complete K10", complete_graph(10)),
            ("book r=5,t=10", book_graph(5, 10)),
            ("split 6+10", split_graph(6, 10, rng)),
            ("path power k=3,n=20", path_power(20, 3)),
            ("random chordal n=20", random_chordal(20, rng))]
    for name, adj in fams:
        omega = max(len(c) for c in maximal_cliques(adj))
        print(f"{name:24s} omega={omega:2d} beta={beta_value(adj):2d} "
              f"cliques={len(maximal_cliques(adj))}")


def t5_scalarization_path():
    table("5. Scalarization on equal-weight paths (Proposition 2.25)")
    print("ell   profile head/tail        supported  unsupported frac")
    for ell in (2, 3, 5, 10, 20, 50, 100):
        adj, A, w = path_scalarization_family(ell)
        prof, _ = dp_compressed(adj, A, w)
        sup = supported_entries(prof)
        print(f"{ell:4d}  F(0)={prof[0]} F(1)={prof[1]} "
              f"F(ell-1)={prof[-2]} F(ell)={prof[-1]}   {sup}   "
              f"{1 - len(sup) / (ell + 1):.3f}")


def t6_unsupported_random():
    table("6. Unsupported entries / concavity on random instances")
    rng = random.Random(109)
    fams = [("chordal n=12", lambda: random_chordal(12, rng)),
            ("tree n=12", lambda: random_tree(12, rng)),
            ("path n=12", lambda: path_graph(12)),
            ("split 5+7", lambda: split_graph(5, 7, rng)),
            ("book 4+8", lambda: book_graph(4, 8)),
            ("complete n=12", lambda: complete_graph(12))]
    for name, gen in fams:
        fracs, concave, trials = [], 0, 60
        for _ in range(trials):
            adj = gen()
            n = len(adj)
            A = {v for v in range(n) if rng.random() < 0.5}
            w = [rng.randint(-2, 3) for _ in range(n)]
            prof, _ = dp_compressed(adj, A, w)
            if len(A) >= 2:
                fracs.append(1 - len(supported_entries(prof)) / (len(A) + 1))
            concave += is_concave(prof)
        print(f"{name:16s} mean unsupported frac={st.mean(fracs):.3f} "
              f"max={max(fracs):.3f} concave profiles={concave}/{trials}")


def t7_formulas_support():
    table("7. Complete-graph formula + full support interval")
    rng = random.Random(113)
    bad = 0
    for _ in range(60):
        n = 10
        A = {v for v in range(n) if rng.random() < 0.5}
        w = [rng.randint(-3, 5) for _ in range(n)]
        bad += complete_profile_formula(n, A, w) != \
            oracle_profile(complete_graph(n), A, w)
    print(f"Proposition 2.24 mismatches: {bad}/60")
    holes = trials = 0
    for _ in range(120):
        n = 12
        adj = random_chordal(n, rng)
        A = {v for v in range(n) if rng.random() < 0.6}
        prof, _ = dp_compressed(adj, A, [rng.randint(-2, 2)
                                         for _ in range(n)])
        trials += 1
        holes += any(v is None for v in prof)
    print(f"profiles with an infeasible q in 0..|A|: {holes}/{trials}")


def _feasible_partial(adj, R, W, S, K):
    """Paper Section 2.1 feasibility of a partial selection at a node."""
    X = R & K
    region = W | S
    for comp in components(adj, region - R):
        neigh = set()
        for v in comp:
            neigh |= adj[v] & R
        if comp & (S - X):      # boundary component: exposed nbhd
            neigh &= region
        if not is_clique(adj, neigh):
            return False
    return True


def _activity(adj, R, W, S, K):
    X = R & K
    if not (S - X):
        return 0
    region = W | S
    for comp in components(adj, region - R):
        if comp & (S - X):
            neigh = set()
            for v in comp:
                neigh |= adj[v] & R
            return 1 if (neigh & W) else 0
    return 0


def t8_active_child():
    table("8. At most one active child (Lemma 2.3) + compatibility (2.4)")
    rng = random.Random(127)
    checked = max_active = compat_bad = active_seen = 0
    for _ in range(40):
        n = 9
        adj = random_chordal(n, rng)
        cliques, tree, parent, children, root, order = \
            _rooted_clique_tree(adj, 0, rng)
        # W_u for every node
        W = {}
        for u in reversed(order):
            S = cliques[u] & cliques[parent[u]] if u != root else frozenset()
            w_u = set(cliques[u] - S)
            for c in children[u]:
                w_u |= W[c]
            W[u] = w_u
        for u in order:
            if len(children[u]) < 2:
                continue
            K = cliques[u]
            S = K & cliques[parent[u]] if u != root else frozenset()
            region = sorted(W[u] | S)
            for mask in range(1 << len(region)):
                R = {region[i] for i in range(len(region))
                     if mask >> i & 1}
                if not _feasible_partial(adj, R, W[u], S, K):
                    continue
                checked += 1
                X = R & K
                act = 0
                for c in children[u]:
                    Sc = K & cliques[c]
                    Rc = R & (W[c] | Sc)
                    a = _activity(adj, Rc, W[c], Sc, cliques[c])
                    act += a
                    if a and not X <= Sc:
                        compat_bad += 1
                active_seen += act > 0
                max_active = max(max_active, act)
    print(f"feasible partial selections checked={checked} "
          f"with an active child={active_seen}")
    print(f"max simultaneously active children={max_active} "
          f"compatibility violations={compat_bad}")


def t9_compression():
    table("9. Boundary compression: state counts uncompressed vs compressed")
    rng = random.Random(131)
    fams = [("complete K12", complete_graph(12)),
            ("star n=20", star_graph(20)),
            ("path n=30", path_graph(30)),
            ("book 5+10", book_graph(5, 10)),
            ("path power k=3 n=30", path_power(30, 3)),
            ("random chordal n=30", random_chordal(30, rng)),
            ("tree n=30", random_tree(30, rng))]
    for name, adj in fams:
        n = len(adj)
        A = set(range(0, n, 2))
        w = [1] * n
        _, su = dp_uncompressed(adj, A, w)
        _, sc = dp_compressed(adj, A, w)
        print(f"{name:24s} beta={sc['beta']:2d} states "
              f"{su['states']:7d} -> {sc['states']:7d} "
              f"({su['states'] / max(sc['states'], 1):.2f}x fewer)")


def t10_scaling():
    table("10. DP scaling on random chordal graphs")
    for n in (50, 100, 200, 400, 800):
        adj = random_chordal(n, random.Random(137))
        A = set(range(0, n, 2))
        w = [(i * 7) % 5 - 2 for i in range(n)]
        t0 = time.time()
        _, s = dp_compressed(adj, A, w)
        print(f"n={n:4d} beta={s['beta']} states={s['states']:8d} "
              f"convolutions={s['convolutions']:6d} "
              f"time={time.time() - t0:.3f}s")


def t11_beta_blowup():
    table("11. The 2^beta wall: book graphs r=1..12 (t=12 pages)")
    for r in range(1, 13):
        adj = book_graph(r, 12)
        n = len(adj)
        A = set(range(0, n, 2))
        w = [i % 5 - 1 for i in range(n)]
        t0 = time.time()
        _, s = dp_compressed(adj, A, w)
        print(f"r={r:2d} n={n:2d} beta={s['beta']:2d} "
              f"states={s['states']:8d} time={time.time() - t0:.3f}s")


def t12_shape():
    table("12. Clique-tree shape at fixed n (states / time)")
    rng = random.Random(139)
    n = 60
    fams = [("path (beta=2)", path_graph(n)),
            ("path power k=3", path_power(n, 3)),
            ("book r=4", book_graph(4, n - 4)),
            ("star (beta=1)", star_graph(n)),
            ("random chordal", random_chordal(n, rng)),
            ("random tree", random_tree(n, rng))]
    for name, adj in fams:
        A = set(range(0, n, 2))
        w = [(i * 3) % 5 - 2 for i in range(n)]
        t0 = time.time()
        _, s = dp_compressed(adj, A, w)
        print(f"{name:18s} beta={s['beta']} cliques="
              f"{len(maximal_cliques(adj)):3d} states={s['states']:7d} "
              f"time={time.time() - t0:.3f}s")


def t13_heuristics():
    table("13. Heuristics vs exact profile (entry-level)")
    rng = random.Random(149)
    fams = [("chordal n=12", lambda: random_chordal(12, rng)),
            ("tree n=12", lambda: random_tree(12, rng)),
            ("path n=14", lambda: path_graph(14)),
            ("book 4+8", lambda: book_graph(4, 8))]
    for name, gen in fams:
        entries = g_exact = l_exact = g_miss = l_miss = 0
        g_gaps, l_gaps = [], []
        for _ in range(30):
            adj = gen()
            n = len(adj)
            A = {v for v in range(n) if rng.random() < 0.5}
            w = [rng.randint(-2, 3) for _ in range(n)]
            exact, _ = dp_compressed(adj, A, w)
            g = greedy_closure_profile(adj, A, w)
            loc = local_search_profile(adj, A, w, rng, restarts=4,
                                       steps=200)
            for e, gv, lv in zip(exact, g, loc):
                entries += 1
                g_exact += gv == e
                l_exact += lv == e
                g_miss += gv is None
                l_miss += lv is None
                if gv is not None:
                    g_gaps.append(e - gv)
                if lv is not None:
                    l_gaps.append(e - lv)
        print(f"{name:14s} greedy exact={g_exact / entries:.3f} "
              f"miss={g_miss:3d} mean gap={st.mean(g_gaps):.2f} | "
              f"local exact={l_exact / entries:.3f} miss={l_miss:3d} "
              f"mean gap={st.mean(l_gaps):.2f}  (entries={entries})")


def t14_convex_counts():
    table("14. How many monophonically convex sets?")
    rng = random.Random(151)
    fams = [("path n=10", path_graph(10)), ("star n=10", star_graph(10)),
            ("complete n=8", complete_graph(8)),
            ("book 3+6", book_graph(3, 6)),
            ("split 4+6", split_graph(4, 6, rng)),
            ("path power k=2 n=10", path_power(10, 2)),
            ("random chordal n=10", random_chordal(10, rng)),
            ("tree n=10", random_tree(10, rng))]
    for name, adj in fams:
        c = count_convex_sets(adj)
        print(f"{name:24s} convex={c:5d} / {1 << len(adj):5d} "
              f"({c / (1 << len(adj)):.3f}) beta={beta_value(adj)}")


def t15_closure():
    table("15. Monophonic closure blow-up and hull size")
    rng = random.Random(157)
    fams = [("path n=14", lambda: path_graph(14)),
            ("tree n=14", lambda: random_tree(14, rng)),
            ("chordal n=14", lambda: random_chordal(14, rng)),
            ("book 4+10", lambda: book_graph(4, 10))]
    for name, gen in fams:
        ratios, full = [], 0
        for _ in range(80):
            adj = gen()
            n = len(adj)
            R = set(rng.sample(range(n), 3))
            C = monophonic_closure(adj, R)
            ratios.append(len(C) / 3)
            full += len(C) == n
        print(f"{name:14s} |closure|/|R| mean={st.mean(ratios):.2f} "
              f"max={max(ratios):.2f} closure=whole graph {full}/80")
    # hull number brute force on small graphs: min |R| with closure = V
    for name, adj in [("path n=8", path_graph(8)),
                      ("star n=8", star_graph(8)),
                      ("book 3+5", book_graph(3, 5)),
                      ("chordal n=8", random_chordal(8, rng))]:
        n = len(adj)
        hull = next(k for k in range(n + 1)
                    if any(len(monophonic_closure(adj, set(R))) == n
                           for R in itertools.combinations(range(n), k)))
        print(f"{name:14s} hull number={hull}")


def main():
    t0 = time.time()
    for fn in (t1_exhaustive, t2_random_oracle, t3_beta_invariance,
               t4_beta_families, t5_scalarization_path,
               t6_unsupported_random, t7_formulas_support, t8_active_child,
               t9_compression, t10_scaling, t11_beta_blowup, t12_shape,
               t13_heuristics, t14_convex_counts, t15_closure):
        fn()
    print(f"\nTotal benchmark time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
