import unittest

import numpy as np
from numba import config, get_num_threads, set_num_threads

from grid import create_grid
from solvers import (
    gauss_seidel, jacobi, parallel_jacobi, parallel_red_black_gauss_seidel, red_black_gauss_seidel,
)


class JacobiTests(unittest.TestCase):
    def test_simultaneous_updates_and_residual_history(self):
        initial = np.zeros((3, 4))
        initial[1, 1] = 8
        original = initial.copy()
        fixed = np.zeros_like(initial, dtype=bool)
        grid, iterations, converged, history = jacobi(initial, tol=0, max_iter=2, fixed_mask=fixed)

        np.testing.assert_array_equal(grid, [[0, 0, 0, 0], [0, 0.5, 0, 0], [0, 0, 0, 0]])
        np.testing.assert_array_equal(initial, original)
        self.assertFalse(np.shares_memory(grid, initial))
        self.assertEqual(iterations, 2)
        self.assertFalse(converged)
        self.assertEqual(history, [8.0, 2.0, 0.5])

    def test_converges_to_harmonic_solution_with_fixed_boundaries(self):
        def harmonic(x, y):
            return x**2 - y**2 + x * y

        def exterior(x, y):
            return np.isclose(x, 0) | np.isclose(x, 2) | np.isclose(y, 0) | np.isclose(y, 1)

        edges = [(exterior, harmonic)]
        initial, fixed = create_grid((0, 2), (0, 1), 0.25, edges)
        original = initial.copy()
        grid, iterations, converged, history = jacobi(initial, 1e-12, 1000, fixed_mask=fixed)

        x = np.arange(9) * 0.25
        y = np.arange(5) * 0.25
        np.testing.assert_allclose(grid, harmonic(x[None, :], y[:, None]), rtol=0, atol=1e-11)
        np.testing.assert_array_equal(grid[[0, -1], :], original[[0, -1], :])
        np.testing.assert_array_equal(grid[:, [0, -1]], original[:, [0, -1]])
        np.testing.assert_array_equal(initial, original)
        self.assertTrue(converged)
        self.assertGreater(iterations, 0)
        self.assertEqual(len(history), iterations + 1)
        self.assertGreater(history[-2], 1e-12)
        self.assertLessEqual(history[-1], 1e-12)

    def test_initial_check_and_zero_iteration_budget(self):
        initial = np.ones((3, 3))
        fixed = np.zeros_like(initial, dtype=bool)
        grid, iterations, converged, history = jacobi(initial, tol=0, max_iter=0, fixed_mask=fixed)
        np.testing.assert_array_equal(grid, initial)
        self.assertFalse(np.shares_memory(grid, initial))
        self.assertEqual((iterations, converged, history), (0, True, [0.0]))

        initial[1, 1] = 3
        grid, iterations, converged, history = jacobi(initial, tol=0, max_iter=0, fixed_mask=fixed)
        np.testing.assert_array_equal(grid, initial)
        self.assertEqual((iterations, converged, history), (0, False, [2.0]))

    def test_convergence_on_last_allowed_sweep(self):
        initial = np.ones((3, 3))
        initial[1, 1] = 0
        fixed = np.zeros_like(initial, dtype=bool)
        grid, iterations, converged, history = jacobi(initial, tol=0, max_iter=1, fixed_mask=fixed)

        np.testing.assert_array_equal(grid, np.ones((3, 3)))
        self.assertEqual((iterations, converged, history), (1, True, [1.0, 0.0]))

    def test_neighbor_average_does_not_overflow_for_large_constant_grid(self):
        initial = np.full((3, 3), 1e308)
        fixed = np.zeros_like(initial, dtype=bool)
        grid, iterations, converged, history = jacobi(initial, tol=0, max_iter=1, fixed_mask=fixed)

        np.testing.assert_array_equal(grid, initial)
        self.assertEqual((iterations, converged, history), (0, True, [0.0]))

    def test_fully_fixed_grid(self):
        initial = np.arange(9).reshape(3, 3)
        fixed = np.ones_like(initial, dtype=bool)
        grid, iterations, converged, history = jacobi(initial, tol=0, max_iter=3, fixed_mask=fixed)

        np.testing.assert_array_equal(grid, initial)
        self.assertEqual(grid.dtype, np.dtype(np.float64))
        self.assertEqual((iterations, converged, history), (0, True, [0.0]))

    def test_fixed_interior_point_is_held_and_excluded_from_residual(self):
        conditions = [
            (lambda x, y: (x == 0) | (x == 3) | (y == 0) | (y == 2), 0),
            (lambda x, y: (x == 1) & (y == 1), 8),
        ]
        initial, fixed = create_grid((0, 3), (0, 2), 1, conditions)
        original = initial.copy()
        original_mask = fixed.copy()

        grid, iterations, converged, history = jacobi(initial, 0, 3, fixed_mask=fixed)

        np.testing.assert_array_equal(grid[1], [0, 8, 2, 0])
        np.testing.assert_array_equal(initial, original)
        np.testing.assert_array_equal(fixed, original_mask)
        self.assertEqual((iterations, converged, history), (1, True, [2.0, 0.0]))

    def test_rejects_invalid_fixed_mask(self):
        grid = np.zeros((3, 3))
        for mask in (None, np.zeros_like(grid), np.zeros((2, 3), dtype=bool)):
            with self.subTest(mask=mask), self.assertRaisesRegex(ValueError, "fixed_mask"):
                jacobi(grid, 0, 1, fixed_mask=mask)

    def test_requires_fixed_mask(self):
        with self.assertRaisesRegex(TypeError, "fixed_mask"):
            jacobi(np.zeros((3, 3)), 0, 1)

    def test_requires_three_points_per_axis(self):
        for shape in ((2, 3), (3, 2)):
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "at least three"):
                jacobi(np.zeros(shape), 0, 1, fixed_mask=np.zeros(shape, dtype=bool))

    def test_invalid_inputs(self):
        grid = np.zeros((3, 3))
        for args in ((grid, -1, 1), (grid, np.nan, 1), (grid, 0, -1),
                     (grid[0], 0, 1), (grid[:1], 0, 1), (grid + np.inf, 0, 1)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                jacobi(*args, fixed_mask=np.zeros_like(args[0], dtype=bool))

        with self.assertRaises(TypeError):
            jacobi(grid, 0, 0.5, fixed_mask=np.zeros_like(grid, dtype=bool))


class GaussSeidelTests(unittest.TestCase):
    def test_sweep_reuses_updated_neighbors_and_holds_fixed_points(self):
        initial = np.zeros((3, 5))
        initial[1, 1] = 8
        fixed = np.zeros_like(initial, dtype=bool)
        fixed[1, 1] = True
        original = initial.copy()
        original_mask = fixed.copy()

        grid, iterations, converged, history = gauss_seidel(initial, 0, 1, fixed)

        np.testing.assert_array_equal(grid[1], [0, 8, 2, 0.5, 0])
        np.testing.assert_array_equal(grid[[0, -1]], original[[0, -1]])
        np.testing.assert_array_equal(initial, original)
        np.testing.assert_array_equal(fixed, original_mask)
        self.assertEqual((iterations, converged, history), (1, False, [2.0, 0.125]))

    def test_serial_solvers_converge_on_same_grid(self):
        def harmonic(x, y):
            return x**2 - y**2 + x * y

        def exterior(x, y):
            return (x == 0) | (x == 2) | (y == 0) | (y == 1)

        conditions = [(exterior, harmonic), (lambda x, y: (x == 1) & (y == 0.5), harmonic)]
        initial, fixed = create_grid((0, 2), (0, 1), 0.25, conditions)
        x = np.arange(9) * 0.25
        y = np.arange(5) * 0.25
        expected = harmonic(x[None, :], y[:, None])
        tol = 1e-12
        jacobi_result = jacobi(initial, tol, 1000, fixed)
        gs_result = gauss_seidel(initial, tol, 1000, fixed)
        rbgs_result = red_black_gauss_seidel(initial, tol, 1000, fixed)

        self.assertEqual(jacobi_result[3][0], gs_result[3][0])
        self.assertEqual(jacobi_result[3][0], rbgs_result[3][0])
        for grid, iterations, converged, history in (jacobi_result, gs_result, rbgs_result):
            np.testing.assert_allclose(grid, expected, rtol=0, atol=1e-11)
            np.testing.assert_array_equal(grid[fixed], initial[fixed])
            self.assertTrue(converged)
            self.assertEqual(len(history), iterations + 1)
            self.assertGreater(history[-2], tol)
            self.assertLessEqual(history[-1], tol)

    def test_initial_residual_with_zero_sweep_budget(self):
        initial = np.ones((3, 3))
        initial[1, 1] = 3
        fixed = np.zeros_like(initial, dtype=bool)

        grid, iterations, converged, history = gauss_seidel(initial, 0, 0, fixed)
        np.testing.assert_array_equal(grid, initial)
        self.assertEqual((iterations, converged, history), (0, False, [2.0]))

        fixed[1, 1] = True
        grid, iterations, converged, history = gauss_seidel(initial, 0, 0, fixed)
        np.testing.assert_array_equal(grid, initial)
        self.assertEqual((iterations, converged, history), (0, True, [0.0]))


class RedBlackGaussSeidelTests(unittest.TestCase):
    def test_red_sweep_precedes_black_and_both_count_as_one_iteration(self):
        initial = np.zeros((3, 6))
        initial[1, 2] = 8
        original = initial.copy()
        fixed = np.zeros_like(initial, dtype=bool)

        grid, iterations, converged, history = red_black_gauss_seidel(initial, 0, 1, fixed)

        expected = np.zeros_like(initial)
        expected[1] = [0, 2, 1, 2, 0.5, 0]
        np.testing.assert_array_equal(grid, expected)
        np.testing.assert_array_equal(initial, original)
        np.testing.assert_array_equal(fixed, np.zeros_like(fixed))
        self.assertEqual((iterations, converged, history), (1, False, [8.0, 1.75]))


class ParallelSolverTests(unittest.TestCase):
    def test_residual_callback_runs_once_per_history_entry(self):
        initial = np.zeros((5, 5))
        initial[0, :] = 4
        fixed = np.zeros_like(initial, dtype=bool)
        parallel_args = (min(2, config.NUMBA_NUM_THREADS),)
        for solver, extra in ((jacobi, ()), (gauss_seidel, ()), (red_black_gauss_seidel, ()),
                              (parallel_jacobi, parallel_args),
                              (parallel_red_black_gauss_seidel, parallel_args)):
            with self.subTest(solver=solver.__name__):
                samples = []
                _, iterations, _, history = solver(
                    initial, 0, 3, fixed, *extra, on_residual=lambda: samples.append(len(samples)),
                )
                self.assertEqual(iterations, 3)
                self.assertEqual(samples, list(range(len(history))))

    def test_parallel_matches_serial_with_fixed_points_and_uneven_partitions(self):
        rng = np.random.default_rng(42)
        for shape in ((3, 3), (5, 8), (8, 4, 5), (4, 8, 5)):
            initial = rng.uniform(-4, 4, size=shape)
            fixed = rng.random(shape) < 0.3
            original, original_mask = initial.copy(), fixed.copy()
            for serial, parallel in ((jacobi, parallel_jacobi),
                                     (red_black_gauss_seidel, parallel_red_black_gauss_seidel)):
                for tol, max_iter in ((0, 0), (0, 5), (1e-8, 300)):
                    expected, *expected_stats = serial(initial, tol, max_iter, fixed)
                    for workers in sorted({1, min(2, config.NUMBA_NUM_THREADS),
                                           min(4, config.NUMBA_NUM_THREADS)}):
                        with self.subTest(shape=shape, solver=parallel.__name__, workers=workers,
                                          tol=tol, max_iter=max_iter):
                            grid, *stats = parallel(initial, tol, max_iter, fixed, workers)
                            np.testing.assert_array_equal(grid, expected)
                            self.assertEqual(stats, expected_stats)
                            np.testing.assert_array_equal(initial, original)
                            np.testing.assert_array_equal(fixed, original_mask)

    def test_invalid_thread_counts(self):
        initial = np.zeros((3, 3))
        fixed = np.zeros_like(initial, dtype=bool)
        for solver in (parallel_jacobi, parallel_red_black_gauss_seidel):
            for threads in (0, -1, config.NUMBA_NUM_THREADS + 1):
                with self.subTest(solver=solver.__name__, threads=threads):
                    with self.assertRaisesRegex(ValueError, "num_threads"):
                        solver(initial, 0, 1, fixed, threads)

    def test_parallel_thread_count_is_restored_even_if_callback_raises(self):
        initial = np.ones((3, 3))
        fixed = np.zeros_like(initial, dtype=bool)
        original = get_num_threads()
        previous = min(2, config.NUMBA_NUM_THREADS)
        try:
            set_num_threads(previous)
            for solver in (parallel_jacobi, parallel_red_black_gauss_seidel):
                with self.subTest(solver=solver.__name__):
                    observed = []
                    solver(initial, 0, 0, fixed, 1, on_residual=lambda: observed.append(get_num_threads()))
                    self.assertEqual(observed, [1])
                    self.assertEqual(get_num_threads(), previous)

                    def fail():
                        raise RuntimeError("callback failure")

                    with self.assertRaisesRegex(RuntimeError, "callback failure"):
                        solver(initial, 0, 0, fixed, 1, on_residual=fail)
                    self.assertEqual(get_num_threads(), previous)
        finally:
            set_num_threads(original)


class ThreeDimensionalTests(unittest.TestCase):
    def test_solvers_converge_on_rectangular_volume_with_fixed_interior(self):
        def harmonic(x, y, z):
            return x**2 + y**2 - 2 * z**2 + x * z

        def exterior(x, y, z):
            return (x == 0) | (x == 3) | (y == 0) | (y == 2) | (z == 0) | (z == 4)

        conditions = [(exterior, harmonic), (lambda x, y, z: (x == 1) & (y == 1) & (z == 2), 37)]
        initial, fixed = create_grid(
            (0, 3), (0, 2), 1, conditions, initial_guess=lambda x, y, z: x + 2 * y + 3 * z,
            z_bounds=(0, 4),
        )
        self.assertEqual(initial.shape, (5, 3, 4))
        self.assertEqual(initial[3, 1, 2], 13)
        self.assertEqual(initial[2, 1, 1], 37)
        self.assertTrue(fixed[2, 1, 1])

        # Use the harmonic value at the fixed interior point for the solve.
        initial[2, 1, 1] = harmonic(1, 1, 2)
        original = initial.copy()
        original_mask = fixed.copy()
        z, y, x = np.ogrid[:5, :3, :4]
        expected = harmonic(x, y, z)
        np.testing.assert_array_equal(initial[fixed], expected[fixed])
        for solver in (jacobi, gauss_seidel, red_black_gauss_seidel):
            with self.subTest(solver=solver.__name__):
                grid, iterations, converged, history = solver(initial, 1e-12, 1000, fixed)
                np.testing.assert_allclose(grid, expected, rtol=0, atol=1e-11)
                np.testing.assert_array_equal(grid[fixed], original[fixed])
                np.testing.assert_array_equal(initial, original)
                np.testing.assert_array_equal(fixed, original_mask)
                self.assertTrue(converged)
                self.assertEqual(len(history), iterations + 1)
                self.assertGreater(history[-2], 1e-12)
                self.assertLessEqual(history[-1], 1e-12)

    def test_requires_both_z_faces(self):
        conditions = [(lambda x, y, z: (x == 0) | (x == 2) | (y == 0) | (y == 2) | (z == 0), 0)]
        with self.assertRaisesRegex(ValueError, "entire outer boundary"):
            create_grid((0, 2), (0, 2), 1, conditions, z_bounds=(0, 2))

    def test_red_black_order_alternates_across_layers(self):
        initial = np.zeros((4, 3, 3))
        initial[1, 1, 1] = 6
        fixed = np.zeros_like(initial, dtype=bool)
        grid, iterations, converged, history = red_black_gauss_seidel(initial, 0, 1, fixed)

        np.testing.assert_allclose(grid[:, 1, 1], [0, 1 / 6, 1, 0])
        self.assertEqual((iterations, converged), (1, False))
        np.testing.assert_allclose(history, [6, 35 / 36])
