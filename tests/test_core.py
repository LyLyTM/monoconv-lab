import itertools
import random
import unittest
from fractions import Fraction

from monoconv_lab.core import (
    beta_value, book_graph, boundary_sizes, complete_graph,
    complete_profile_formula, core_clique_number, count_convex_sets,
    cycle_graph, dp_compressed, dp_uncompressed, greedy_closure_profile,
    is_chordal, is_concave, is_convex, is_convex_bruteforce,
    local_search_profile, make_graph, maximal_cliques,
    monophonic_closure, oracle_profile, path_graph, path_power,
    path_scalarization_family, private_profiles, random_chordal,
    random_tree, scalarization_sweep, split_graph, star_graph,
    supported_entries,
)


class TestConvexity(unittest.TestCase):
    def test_component_vs_induced_path_definition(self):
        rng = random.Random(11)
        for _ in range(60):
            n = rng.randint(2, 8)
            pairs = list(itertools.combinations(range(n), 2))
            adj = make_graph(n, [e for e in pairs if rng.random() < 0.4])
            for mask in range(1 << n):
                R = {v for v in range(n) if mask >> v & 1}
                self.assertEqual(is_convex(adj, R),
                                 is_convex_bruteforce(adj, R))

    def test_path_convex_sets_are_intervals(self):
        n = 9
        adj = path_graph(n)
        self.assertEqual(count_convex_sets(adj), n * (n + 1) // 2 + 1)

    def test_complete_all_sets_convex(self):
        self.assertEqual(count_convex_sets(complete_graph(7)), 128)

    def test_closure_is_convex_and_minimal(self):
        rng = random.Random(3)
        for _ in range(80):
            n = rng.randint(3, 10)
            adj = random_chordal(n, rng)
            R = {v for v in range(n) if rng.random() < 0.3}
            C = monophonic_closure(adj, R)
            self.assertTrue(R <= C)
            self.assertTrue(is_convex(adj, C))
            for v in C - R:      # removing a forced vertex breaks it
                self.assertFalse(is_convex(adj, C - {v}))


class TestChordalStructure(unittest.TestCase):
    def test_chordal_detection(self):
        self.assertTrue(is_chordal(path_graph(6)))
        self.assertTrue(is_chordal(book_graph(3, 4)))
        self.assertFalse(is_chordal(cycle_graph(4)))
        self.assertFalse(is_chordal(cycle_graph(5)))

    def test_random_chordal_is_chordal(self):
        rng = random.Random(5)
        for _ in range(50):
            self.assertTrue(is_chordal(random_chordal(12, rng)))

    def test_maximal_cliques_book(self):
        cliques = maximal_cliques(book_graph(3, 4))
        self.assertEqual(len(cliques), 4)
        self.assertTrue(all(len(c) == 4 for c in cliques))

    def test_beta_families(self):
        self.assertEqual(beta_value(complete_graph(8)), 0)
        self.assertEqual(beta_value(path_graph(10)), 2)
        self.assertEqual(beta_value(star_graph(10)), 1)
        self.assertEqual(beta_value(book_graph(5, 3)), 5)
        self.assertEqual(beta_value(random_tree(15, random.Random(1))), 2)

    def test_beta_equals_core_clique_number(self):
        rng = random.Random(7)
        for _ in range(60):
            adj = random_chordal(rng.randint(2, 12), rng)
            self.assertEqual(beta_value(adj), core_clique_number(adj))

    def test_beta_is_max_boundary_any_tree(self):
        rng = random.Random(9)
        for _ in range(40):
            adj = random_chordal(12, rng)
            for _ in range(5):
                self.assertEqual(max(boundary_sizes(adj, rng)),
                                 beta_value(adj))


class TestDP(unittest.TestCase):
    def check(self, adj, A, w, rng=None):
        oracle = oracle_profile(adj, A, w)
        unc, _ = dp_uncompressed(adj, A, w, rng=rng)
        comp, stats = dp_compressed(adj, A, w, rng=rng)
        self.assertEqual(oracle, unc)
        self.assertEqual(oracle, comp)
        return oracle, stats

    def test_exhaustive_up_to_4(self):
        # Paper Table 1 counts: chordal graphs on 1..4 vertices.
        counts = {}
        for n in range(1, 5):
            pairs = list(itertools.combinations(range(n), 2))
            c = 0
            for mask in range(1 << len(pairs)):
                adj = make_graph(
                    n, [pairs[i] for i in range(len(pairs))
                        if mask >> i & 1])
                if not is_chordal(adj):
                    continue
                c += 1
                self.check(adj, set(range(0, n, 2)),
                           [1 if v % 2 else -1 for v in range(n)])
            counts[n] = c
        self.assertEqual(counts, {1: 1, 2: 2, 3: 8, 4: 61})

    def test_random_chordal(self):
        rng = random.Random(13)
        for _ in range(80):
            n = rng.randint(1, 11)
            adj = random_chordal(n, rng, p=rng.choice([0.3, 0.55, 0.85]))
            A = {v for v in range(n) if rng.random() < 0.5}
            w = [rng.randint(-3, 4) for _ in range(n)]
            self.check(adj, A, w, rng=rng)

    def test_split_and_book(self):
        rng = random.Random(17)
        for _ in range(30):
            adj = split_graph(4, 6, rng)
            A = {v for v in range(10) if rng.random() < 0.5}
            self.check(adj, A, [rng.randint(-2, 3) for _ in range(10)])
        adj = book_graph(4, 5)
        self.check(adj, set(range(0, 9, 2)), list(range(9)))

    def test_disconnected_and_empty_A(self):
        adj = make_graph(6, [(0, 1), (1, 2), (3, 4)])
        self.check(adj, set(), [5, -1, 2, 3, 0, 7])
        self.check(adj, set(range(6)), [1] * 6)
        self.assertEqual(dp_compressed([], set(), [])[0], [0])

    def test_fraction_weights_exact(self):
        rng = random.Random(19)
        for _ in range(25):
            n = 8
            adj = random_chordal(n, rng)
            A = {v for v in range(n) if rng.random() < 0.5}
            w = [Fraction(rng.randint(-5, 5), rng.choice([2, 3, 7]))
                 for _ in range(n)]
            self.check(adj, A, w)

    def test_support_is_full_interval(self):
        rng = random.Random(23)
        for _ in range(50):
            n = 10
            adj = random_chordal(n, rng)
            A = {v for v in range(n) if rng.random() < 0.6}
            prof, _ = dp_compressed(adj, A, [rng.randint(-2, 2)
                                             for _ in range(n)])
            self.assertTrue(all(v is not None for v in prof))

    def test_private_profiles(self):
        phi, psi = private_profiles({0, 1, 2, 3}, {0, 1},
                                    [5, -1, 3, -2])
        self.assertEqual(phi, [3, 8, 7])   # c=3, A weights 5,-1 sorted
        self.assertEqual(psi, [3, 8, 7])
        phi, psi = private_profiles({0, 1}, {0, 1}, [2, 3])
        self.assertEqual((phi, psi), ([0, 3, 5], [None, 3, 5]))
        phi, psi = private_profiles({0}, set(), [-4])
        self.assertEqual((phi, psi), ([0], [-4]))


class TestScalarization(unittest.TestCase):
    def test_path_family_formula(self):
        for ell in range(2, 15):
            adj, A, w = path_scalarization_family(ell)
            prof, _ = dp_compressed(adj, A, w)
            expected = [q + 1 for q in range(ell)] + [ell + 2]
            self.assertEqual(prof, expected)
            self.assertEqual(supported_entries(prof), [0, ell])

    def test_small_example_from_paper(self):
        # P3 centre x, leaves y,z; A={x,y}, w=(2,5,4) -> (4,6,11)
        adj = make_graph(3, [(0, 1), (0, 2)])
        prof = oracle_profile(adj, {0, 1}, [2, 5, 4])
        self.assertEqual(prof, [4, 6, 11])
        self.assertEqual(supported_entries(prof), [0, 2])

    def test_sweep_recovers_only_supported(self):
        adj, A, w = path_scalarization_family(6)
        rec = scalarization_sweep(adj, A, w,
                                  [x / 4 for x in range(-12, 13)])
        self.assertTrue(set(rec) <= {0, 6})

    def test_complete_formula(self):
        rng = random.Random(29)
        for _ in range(30):
            n = 9
            A = {v for v in range(n) if rng.random() < 0.5}
            w = [rng.randint(-3, 5) for _ in range(n)]
            self.assertEqual(complete_profile_formula(n, A, w),
                             oracle_profile(complete_graph(n), A, w))
            self.assertTrue(is_concave(complete_profile_formula(n, A, w)))


class TestHeuristics(unittest.TestCase):
    def test_heuristics_never_beat_oracle(self):
        rng = random.Random(31)
        for _ in range(20):
            n = 10
            adj = random_chordal(n, rng)
            A = {v for v in range(n) if rng.random() < 0.5}
            w = [rng.randint(-2, 3) for _ in range(n)]
            exact, _ = dp_compressed(adj, A, w)
            for heur in (greedy_closure_profile(adj, A, w),
                         local_search_profile(adj, A, w, rng,
                                              restarts=3, steps=100)):
                for e, h in zip(exact, heur):
                    if h is not None:
                        self.assertLessEqual(h, e)


if __name__ == "__main__":
    unittest.main()
