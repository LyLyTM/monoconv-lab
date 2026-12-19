"""Weighted monophonic-convex optimization on chordal graphs (toy scale).

Simulation of Zhang, Fang & Su, "Weighted Monophonic-Convex Optimization
on Chordal Graphs via Clique-Tree Dynamic Programming"
(arXiv:2612.22162, submitted 2026-12-14).

A set R is monophonically convex when it contains every vertex of every
induced path between two vertices of R.  Given a chordal graph H, a
designated set A and vertex weights w, the profile is

    F(q) = max { w(R) : R monophonically convex, |A cap R| = q }.

Implemented here, following the paper's Section 2:

* the component-neighbourhood characterisation (Proposition 2.1) and a
  brute-force induced-path check, cross-validated against each other;
* a subset-enumeration oracle for the full profile;
* maximal cliques (maximum cardinality search), clique trees (maximum
  spanning tree over clique intersections) and the boundary parameter
  beta, with its non-simplicial-core characterisation (Proposition 2.9);
* the uncompressed clique-tree DP of Section 2.2 (states X subseteq K_u
  plus an activity flag, sequential Z/O aggregation exploiting that at
  most one child can be active, Lemmas 2.3-2.5);
* the boundary-compressed DP of Section 2.4 (states Y subseteq B_u,
  private vertices eliminated through the count-indexed profiles
  Phi/Psi, Theorem 2.11);
* scalarization support analysis (Proposition 2.25: on an equal-weight
  path almost every profile entry is unsupported), the complete-graph
  closed form (Proposition 2.24), and simple heuristics (greedy closure,
  local search) that try -- and often fail -- to recover the profile.

Profiles are lists indexed by q = 0..|A|; ``None`` stands for -infinity
(infeasible).  Weights may be ints or ``fractions.Fraction``.
"""

from __future__ import annotations

import itertools
import random
from collections import deque

# ---------------------------------------------------------------- graphs


def make_graph(n, edges):
    adj = [set() for _ in range(n)]
    for u, v in edges:
        if u == v:
            continue
        adj[u].add(v)
        adj[v].add(u)
    return adj


def path_graph(n):
    return make_graph(n, [(i, i + 1) for i in range(n - 1)])


def star_graph(n):
    return make_graph(n, [(0, i) for i in range(1, n)])


def complete_graph(n):
    return make_graph(n, itertools.combinations(range(n), 2))


def cycle_graph(n):
    return make_graph(n, [(i, (i + 1) % n) for i in range(n)])


def book_graph(r, t):
    """r-clique X plus t independent vertices each adjacent to all of X.

    The paper's example with beta = r: maximal cliques X + {x_i}, every
    vertex of X non-simplicial.
    """
    edges = list(itertools.combinations(range(r), 2))
    for i in range(t):
        x = r + i
        edges += [(v, x) for v in range(r)]
    return make_graph(r + t, edges)


def split_graph(r, t, rng, p=0.5):
    """Clique of size r plus independent set of size t, random bipartite."""
    edges = list(itertools.combinations(range(r), 2))
    for i in range(t):
        x = r + i
        for v in range(r):
            if rng.random() < p:
                edges.append((v, x))
    return make_graph(r + t, edges)


def path_power(n, k):
    """k-th power of a path: chordal, maximal cliques are windows."""
    return make_graph(n, [(i, j) for i in range(n)
                          for j in range(i + 1, min(n, i + k + 1))])


def random_chordal(n, rng, p=0.55, start_clique=2):
    """Grow by attaching each new vertex to a random subset of an
    existing maximal clique (the paper's random test construction)."""
    if n == 0:
        return []
    k0 = min(start_clique, n)
    adj = [set() for _ in range(n)]
    for u, v in itertools.combinations(range(k0), 2):
        adj[u].add(v)
        adj[v].add(u)
    built = k0
    while built < n:
        cliques = maximal_cliques([set(a) for a in adj[:built]])
        base = rng.choice(cliques)
        chosen = [v for v in base if rng.random() < p]
        v = built
        for u in chosen:
            adj[u].add(v)
            adj[v].add(u)
        built += 1
    return adj


def random_tree(n, rng):
    edges = []
    for v in range(1, n):
        edges.append((rng.randrange(v), v))
    return make_graph(n, edges)


def is_clique(adj, verts):
    vs = list(verts)
    return all(vs[j] in adj[vs[i]]
               for i in range(len(vs)) for j in range(i + 1, len(vs)))


# ------------------------------------------------------- chordal structure


def mcs_order(adj):
    """Maximum cardinality search order (reverse is a PEO if chordal)."""
    n = len(adj)
    weight = [0] * n
    used = [False] * n
    order = []
    for _ in range(n):
        v = max((i for i in range(n) if not used[i]),
                key=lambda i: (weight[i], -i))
        used[v] = True
        order.append(v)
        for u in adj[v]:
            if not used[u]:
                weight[u] += 1
    return order


def is_chordal(adj):
    order = mcs_order(adj)          # MCS order; check PEO on reversed
    pos = {v: i for i, v in enumerate(reversed(order))}
    for v in range(len(adj)):
        later = [u for u in adj[v] if pos[u] > pos[v]]
        if later:
            parent = min(later, key=lambda u: pos[u])
            if not all(u == parent or u in adj[parent] for u in later):
                return False
    return True


def maximal_cliques(adj):
    n = len(adj)
    if n == 0:
        return []
    order = list(reversed(mcs_order(adj)))   # perfect elimination order
    pos = {v: i for i, v in enumerate(order)}
    cand = []
    for v in order:
        later = [u for u in adj[v] if pos[u] > pos[v]]
        cand.append(frozenset([v] + later))
    out = []
    for c in cand:
        if not any(c < d for d in cand):
            if c not in out:
                out.append(c)
    return out


def clique_tree(adj, rng=None):
    """Maximum spanning tree over maximal cliques (weight = |intersection|).

    Returns (cliques, tree_adj) where tree_adj indexes cliques.
    Random tie-breaking when rng is given (different valid clique trees).
    """
    cliques = maximal_cliques(adj)
    m = len(cliques)
    pairs = []
    for i, j in itertools.combinations(range(m), 2):
        w = len(cliques[i] & cliques[j])
        tie = rng.random() if rng else 0.0
        pairs.append((-w, tie, i, j))
    pairs.sort()
    parent = list(range(m))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    tree = [[] for _ in range(m)]
    for negw, _tie, i, j in pairs:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
            tree[i].append(j)
            tree[j].append(i)
    return cliques, tree


def simplicial_vertices(adj):
    return {v for v in range(len(adj)) if is_clique(adj, adj[v])}


def beta_value(adj):
    """beta(H) = max_K |K cap C(H)|, C = non-simplicial core (Prop. 2.9)."""
    if not adj:
        return 0
    core = set(range(len(adj))) - simplicial_vertices(adj)
    return max((len(k & core) for k in maximal_cliques(adj)), default=0)


def core_clique_number(adj):
    """omega(H[C(H)]) by brute force; should equal beta_value."""
    core = sorted(set(range(len(adj))) - simplicial_vertices(adj))
    best = 0
    for r in range(len(core), 0, -1):
        if any(is_clique(adj, sub)
               for sub in itertools.combinations(core, r)):
            return r
    return best


def boundary_sizes(adj, rng=None, root=0):
    """|B_u| for every clique-tree node under a rooting.

    B_u = union of intersections of K_u with neighbouring cliques, which
    the paper shows is rooting-independent; max_u |B_u| = beta.
    """
    cliques, tree = clique_tree(adj, rng)
    out = []
    for u, k in enumerate(cliques):
        b = set()
        for v in tree[u]:
            b |= k & cliques[v]
        out.append(len(b))
    return out


# ------------------------------------------------------------ convexity


def components(adj, verts):
    verts = set(verts)
    seen = set()
    comps = []
    for s in verts:
        if s in seen:
            continue
        comp = set()
        stack = [s]
        seen.add(s)
        while stack:
            v = stack.pop()
            comp.add(v)
            for u in adj[v] & verts:
                if u not in seen:
                    seen.add(u)
                    stack.append(u)
        comps.append(comp)
    return comps


def is_convex(adj, R):
    """Proposition 2.1: N(C) is a clique for every component C of H - R."""
    R = set(R)
    rest = set(range(len(adj))) - R
    for comp in components(adj, rest):
        neigh = set()
        for v in comp:
            neigh |= adj[v] & R
        if not is_clique(adj, neigh):
            return False
    return True


def is_convex_bruteforce(adj, R):
    """Defining condition: every induced path between R-vertices lies in R."""
    R = set(R)
    n = len(adj)
    # enumerate simple paths via DFS from each start in R
    def dfs(path, seen):
        last = path[-1]
        if len(path) >= 3 and last in R:
            # check induced
            induced = True
            for i in range(len(path)):
                for j in range(i + 2, len(path)):
                    if path[j] in adj[path[i]]:
                        induced = False
                        break
                if not induced:
                    break
            if induced and any(v not in R for v in path[1:-1]):
                return False
        for u in adj[last]:
            if u not in seen:
                seen.add(u)
                path.append(u)
                if not dfs(path, seen):
                    return False
                path.pop()
                seen.discard(u)
        return True

    for s in R:
        if not dfs([s], {s}):
            return False
    return True


def monophonic_closure(adj, R):
    """Smallest monophonically convex set containing R (iterate Prop. 2.1
    violations: add a shortest path through the offending component)."""
    R = set(R)
    while True:
        rest = set(range(len(adj))) - R
        added = False
        for comp in components(adj, rest):
            neigh = set()
            for v in comp:
                neigh |= adj[v] & R
            bad = None
            for x, y in itertools.combinations(sorted(neigh), 2):
                if y not in adj[x]:
                    bad = (x, y)
                    break
            if bad is None:
                continue
            x, y = bad
            # BFS x -> y through comp
            prev = {x: None}
            dq = deque([x])
            while dq:
                v = dq.popleft()
                if v == y:
                    break
                nxt = adj[v] & (comp | {y})
                for u in nxt:
                    if u not in prev:
                        prev[u] = v
                        dq.append(u)
            v = y
            while v is not None:
                if v in comp:
                    R.add(v)
                    added = True
                v = prev[v]
            break
        if not added:
            return R


def count_convex_sets(adj):
    n = len(adj)
    return sum(1 for mask in range(1 << n)
               if is_convex(adj, {v for v in range(n) if mask >> v & 1}))


# ---------------------------------------------------------------- oracle


def oracle_profile(adj, A, w):
    """F(q) by enumerating all subsets.  Returns list length |A|+1."""
    n = len(adj)
    A = set(A)
    prof = [None] * (len(A) + 1)
    for mask in range(1 << n):
        R = {v for v in range(n) if mask >> v & 1}
        if not is_convex(adj, R):
            continue
        q = len(R & A)
        val = sum((w[v] for v in R), 0)
        if prof[q] is None or val > prof[q]:
            prof[q] = val
    return prof


def oracle_best_set(adj, A, w, q):
    n = len(adj)
    A = set(A)
    best, best_r = None, None
    for mask in range(1 << n):
        R = {v for v in range(n) if mask >> v & 1}
        if len(R & A) != q or not is_convex(adj, R):
            continue
        val = sum((w[v] for v in R), 0)
        if best is None or val > best:
            best, best_r = val, R
    return best, best_r


# ------------------------------------------------------------- DP helpers


def convolve(f, g, cap):
    """Max-plus convolution of profiles (None = -inf), truncated to cap."""
    out = [None] * (cap + 1)
    for i, a in enumerate(f):
        if a is None or i > cap:
            continue
        for j, b in enumerate(g):
            if b is None or i + j > cap:
                continue
            val = a + b
            if out[i + j] is None or val > out[i + j]:
                out[i + j] = val
    return out


def profile_max(f, g):
    return [b if a is None else a if b is None else max(a, b)
            for a, b in zip(f, g)]


def shift_profile(f, dq, dw, cap):
    out = [None] * (cap + 1)
    for i, a in enumerate(f):
        if a is not None and i + dq <= cap:
            out[i + dq] = a + dw
    return out


def _rooted_clique_tree(adj, root, rng):
    cliques, tree = clique_tree(adj, rng)
    m = len(cliques)
    if m == 0:
        return cliques, [], [], []
    root = root % m
    parent = [-1] * m
    order = [root]
    parent[root] = root
    for u in order:
        for v in tree[u]:
            if parent[v] == -1:
                parent[v] = u
                order.append(v)
    children = [[] for _ in range(m)]
    for u in range(m):
        if u != root:
            children[parent[u]].append(u)
    return cliques, tree, parent, children, root, order


def _subsets(s):
    s = sorted(s)
    for mask in range(1 << len(s)):
        yield frozenset(s[i] for i in range(len(s)) if mask >> i & 1)



def _project_children(children_u, K, cliques, D, cap):
    """Group child tables by separator signature (paper Appendix C idea):
    proj[c][key] = (inactive profile, active profile) maximised over all
    child signatures agreeing with key on the separator."""
    proj = {}
    for c in children_u:
        Si = K & cliques[c]
        groups = {}
        for sig, acts in D[c].items():
            key = sig & Si
            if key in groups:
                e0, a0 = groups[key]
                groups[key] = (profile_max(e0, acts[0]),
                               profile_max(a0, acts[1]))
            else:
                groups[key] = (list(acts[0]), list(acts[1]))
        proj[c] = groups
    return proj

def dp_uncompressed(adj, A, w, root=0, rng=None):
    """Section 2.2 DP.  Returns (profile, stats dict)."""
    A = set(A)
    cap = len(A)
    if not adj:
        return [0] + [None] * cap, {"states": 0, "convolutions": 0}
    cliques, tree, parent, children, root, order = \
        _rooted_clique_tree(adj, root, rng)
    stats = {"states": 0, "convolutions": 0, "active_terms": 0}
    D = {}
    for u in reversed(order):
        K = cliques[u]
        S = K & cliques[parent[u]] if u != root else frozenset()
        I = K - S
        proj = _project_children(children[u], K, cliques, D, cap)
        table = {}
        for X in _subsets(K):
            Z = [0] + [None] * cap
            O = [None] * (cap + 1)
            for c in children[u]:
                Si = K & cliques[c]
                E, B = proj[c][X & Si]
                if not X <= Si:
                    B = [None] * (cap + 1)   # Lemma 2.4 compatibility
                elif any(v is not None for v in B):
                    stats["active_terms"] += 1
                Z_new = convolve(Z, E, cap)
                O = profile_max(convolve(O, E, cap), convolve(Z, B, cap))
                Z = Z_new
                stats["convolutions"] += 3
            q0 = len(A & X & I)
            w0 = sum((w[v] for v in X & I), 0)
            b = 1 if (S - X) else 0
            t = 1 if (X & I) else 0
            entry = [[None] * (cap + 1), [None] * (cap + 1)]
            entry[b * t] = profile_max(
                entry[b * t], shift_profile(Z, q0, w0, cap))
            entry[b] = profile_max(
                entry[b], shift_profile(O, q0, w0, cap))
            table[X] = entry
            stats["states"] += 2 * (cap + 1)
        D[u] = table
    prof = [None] * (cap + 1)
    for X, acts in D[root].items():
        prof = profile_max(prof, acts[0])
    return prof, stats


def private_profiles(P, A, w):
    """Phi_u and Psi_u of Section 2.4 (private vertices of one clique)."""
    P = set(P)
    A = set(A)
    a_weights = sorted((w[v] for v in P & A), reverse=True)
    c = sum((max(w[v], 0) for v in P - A), 0)
    phi = []
    run = c
    phi.append(run)
    for a in a_weights:
        run += a
        phi.append(run)
    psi = list(phi)
    if not (P - A):
        psi[0] = None
    else:
        pos = [w[v] for v in P - A if w[v] > 0]
        psi[0] = sum(pos, 0) if pos else max(w[v] for v in P - A)
    return phi, psi


def dp_compressed(adj, A, w, root=0, rng=None):
    """Section 2.4 boundary-compressed DP.  Returns (profile, stats)."""
    A = set(A)
    cap = len(A)
    if not adj:
        return [0] + [None] * cap, {"states": 0, "convolutions": 0}
    cliques, tree, parent, children, root, order = \
        _rooted_clique_tree(adj, root, rng)
    stats = {"states": 0, "convolutions": 0, "active_terms": 0,
             "max_boundary": 0}
    D = {}
    Bnd = {}
    for u in reversed(order):
        K = cliques[u]
        S = K & cliques[parent[u]] if u != root else frozenset()
        I = K - S
        J = set()
        for c in children[u]:
            J |= I & cliques[c]
        J = frozenset(J)
        P = I - J
        B = frozenset(S | J)
        Bnd[u] = B
        stats["max_boundary"] = max(stats["max_boundary"], len(B))
        phi, psi = private_profiles(P, A, w)
        proj = _project_children(children[u], K, cliques, D, cap)
        table = {}
        for Y in _subsets(B):
            Z = [0] + [None] * cap
            O = [None] * (cap + 1)
            for c in children[u]:
                Si = K & cliques[c]
                E, Act = proj[c][Y & Si]
                if not Y <= Si:
                    Act = [None] * (cap + 1)
                elif any(v is not None for v in Act):
                    stats["active_terms"] += 1
                Z_new = convolve(Z, E, cap)
                O = profile_max(convolve(O, E, cap), convolve(Z, Act, cap))
                Z = Z_new
                stats["convolutions"] += 3
            b = 1 if (S - Y) else 0
            qJ = len(A & Y & J)
            wJ = sum((w[v] for v in Y & J), 0)
            entry = [[None] * (cap + 1), [None] * (cap + 1)]
            if b == 0:
                cand = shift_profile(convolve(phi, Z, cap), qJ, wJ, cap)
                entry[0] = profile_max(entry[0], cand)
                stats["convolutions"] += 1
            elif Y & J:
                cand = shift_profile(convolve(phi, Z, cap), qJ, wJ, cap)
                entry[1] = profile_max(entry[1], cand)
                stats["convolutions"] += 1
            else:
                entry[0] = profile_max(entry[0], Z)
                entry[1] = profile_max(entry[1], convolve(psi, Z, cap))
                stats["convolutions"] += 1
            entry[b] = profile_max(
                entry[b], shift_profile(O, qJ, wJ, cap))
            table[Y] = entry
            stats["states"] += 2 * (cap + 1)
        D[u] = table
    prof = [None] * (cap + 1)
    for Y, acts in D[root].items():
        prof = profile_max(prof, acts[0])
    stats["beta"] = beta_value(adj)
    return prof, stats


# ---------------------------------------------------------- scalarization


def supported_entries(prof):
    """q is supported if F(q) + lam*q is maximal for some real lam.

    Equivalent to (q, F(q)) not lying strictly below a chord of the
    profile graph.  Infeasible (None) entries are unsupported.
    """
    pts = [(q, v) for q, v in enumerate(prof) if v is not None]
    out = []
    for q, v in pts:
        ok = True
        for q1, v1 in pts:
            for q2, v2 in pts:
                if q1 < q < q2:
                    # chord height at q, exact cross-multiplication
                    lhs = v * (q2 - q1)
                    rhs = v1 * (q2 - q) + v2 * (q - q1)
                    if lhs < rhs:
                        ok = False
        if ok:
            out.append(q)
    return out


def scalarization_sweep(adj, A, w, lambdas):
    """For each lambda, solve max w(R) + lam|A cap R| by oracle and
    record which profile coordinate q = |A cap R| it recovers."""
    n = len(adj)
    A = set(A)
    recovered = {}
    for lam in lambdas:
        best, best_q = None, None
        for mask in range(1 << n):
            R = {v for v in range(n) if mask >> v & 1}
            if not is_convex(adj, R):
                continue
            val = sum((w[v] for v in R), 0) + lam * len(R & A)
            if best is None or val > best:
                best, best_q = val, len(R & A)
        recovered.setdefault(best_q, []).append(lam)
    return recovered


def path_scalarization_family(ell):
    """Proposition 2.25: P_{ell+2}, A = internal vertices, unit weights."""
    adj = path_graph(ell + 2)
    A = set(range(1, ell + 1))
    w = [1] * (ell + 2)
    return adj, A, w


def complete_profile_formula(n, A, w):
    """Proposition 2.24 closed form for K_n."""
    A = set(A)
    a = sorted((w[v] for v in A), reverse=True)
    base = sum((max(w[v], 0) for v in range(n) if v not in A), 0)
    prof = [base]
    run = base
    for x in a:
        run += x
        prof.append(run)
    return prof


def is_concave(prof):
    vals = [v for v in prof if v is not None]
    diffs = [vals[i + 1] - vals[i] for i in range(len(vals) - 1)]
    return all(diffs[i] >= diffs[i + 1] for i in range(len(diffs) - 1))


# -------------------------------------------------------------- heuristics


def greedy_closure_profile(adj, A, w):
    """Greedily add the vertex whose closure gives best weight gain;
    record the best feasible weight seen at each count q along the way
    (plus all singletons / empty set).  A heuristic, not exact."""
    n = len(adj)
    A = set(A)
    prof = [None] * (len(A) + 1)

    def record(R):
        q = len(R & A)
        val = sum((w[v] for v in R), 0)
        if prof[q] is None or val > prof[q]:
            prof[q] = val

    record(set())
    for v in range(n):
        record({v})
    R = set()
    while len(R) < n:
        best_gain, best_R = None, None
        for v in range(n):
            if v in R:
                continue
            cand = monophonic_closure(adj, R | {v})
            gain = sum((w[u] for u in cand - R), 0)
            if best_gain is None or gain > best_gain:
                best_gain, best_R = gain, cand
        if best_R is None or best_R == R:
            break
        R = best_R
        record(R)
        if best_gain is not None and best_gain < 0 and len(R) >= n:
            break
    return prof


def local_search_profile(adj, A, w, rng, restarts=8, steps=400):
    """For each target q, hill-climb w(R) - M*||A cap R| - q| over convex
    sets by single-vertex flips (additions go through closure)."""
    n = len(adj)
    A = set(A)
    big = sum(abs(x) for x in w) + 1
    prof = [None] * (len(A) + 1)
    for q in range(len(A) + 1):
        best = None
        for _ in range(restarts):
            R = monophonic_closure(
                adj, {v for v in range(n) if rng.random() < 0.3})

            def score(S):
                return (sum((w[v] for v in S), 0)
                        - big * abs(len(S & A) - q))

            cur = score(R)
            for _step in range(steps):
                improved = False
                order = list(range(n))
                rng.shuffle(order)
                for v in order:
                    if v in R:
                        cand = R - {v}
                        if not is_convex(adj, cand):
                            continue
                    else:
                        cand = monophonic_closure(adj, R | {v})
                    s = score(cand)
                    if s > cur:
                        R, cur = cand, s
                        improved = True
                        break
                if not improved:
                    break
            if len(R & A) == q:
                val = sum((w[v] for v in R), 0)
                if best is None or val > best:
                    best = val
        prof[q] = best
    return prof


def profile_gap(exact, heur):
    """Per-entry shortfall exact - heur (None when heur infeasible)."""
    out = []
    for e, h in zip(exact, heur):
        if e is None:
            out.append(None)
        elif h is None:
            out.append(float("inf"))
        else:
            out.append(e - h)
    return out
