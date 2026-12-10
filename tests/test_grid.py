import unittest

import numpy as np

from grid import create_grid


class CreateGridTests(unittest.TestCase):
    def test_rectangular_grid_with_constant_values_and_corner_precedence(self):
        conditions = [
            (lambda x, y: np.isclose(x, 0), 1),
            (lambda x, y: np.isclose(x, 2), 2),
            (lambda x, y: np.isclose(y, -1), 3),
            (lambda x, y: np.isclose(y, 0.5), 4),
        ]
        potential, fixed = create_grid((0, 2), (-1, 0.5), 0.5, conditions, -7)

        self.assertEqual(potential.dtype, np.dtype(np.float64))
        np.testing.assert_array_equal(
            potential,
            [
                [3, 3, 3, 3, 3],
                [1, -7, -7, -7, 2],
                [1, -7, -7, -7, 2],
                [4, 4, 4, 4, 4],
            ],
        )
        self.assertEqual(fixed.dtype, np.dtype(bool))
        np.testing.assert_array_equal(fixed, potential != -7)

    def test_coordinate_functions_reproduce_a_harmonic_potential(self):
        def harmonic(x, y):
            return x**2 - y**2

        edges = [(lambda x, y: (
            np.isclose(x, 1.0) | np.isclose(x, 1.3)
            | np.isclose(y, -0.2) | np.isclose(y, 0.0)
        ), harmonic)]
        potential, _ = create_grid((1.0, 1.3), (-0.2, 0.0), 0.1, edges, harmonic)

        x = np.array([1.0, 1.1, 1.2, 1.3])
        y = np.array([-0.2, -0.1, 0.0])
        np.testing.assert_allclose(potential, harmonic(x[None, :], y[:, None]))

    def test_defaults_to_zero_interior(self):
        conditions = [(lambda x, y: (x == 0) | (x == 2) | (y == 0) | (y == 2), 1)]
        potential, _ = create_grid((0, 2), (0, 2), 1, conditions)
        self.assertEqual(potential[1, 1], 0)

    def test_interior_line_curve_point_and_region_are_fixed(self):
        conditions = [
            (lambda x, y: (x == 0) | (x == 4) | (y == 0) | (y == 4), 0),
            (lambda x, y: x == 1, 1),
            (lambda x, y: np.isclose(y, (x - 1) ** 2), lambda x, y: x + y),
            (lambda x, y: (x >= 2) & (y >= 2), 8),
            (lambda x, y: (x == 2) & (y == 1), 9),
        ]
        potential, fixed = create_grid((0, 4), (0, 4), 1, conditions, -1)

        np.testing.assert_array_equal(
            potential,
            [
                [0, 1, 0, 0, 0],
                [1, 1, 9, -1, 0],
                [0, 1, 8, 8, 8],
                [0, 1, 8, 8, 8],
                [0, 1, 8, 8, 8],
            ],
        )
        np.testing.assert_array_equal(fixed, potential != -1)

    def test_tuple_boundary_conditions_require_full_outer_boundary_coverage(self):
        with self.assertRaisesRegex(ValueError, "cover the entire outer boundary"):
            create_grid((0, 2), (0, 2), 1, [(lambda x, y: y == 0, 1)])

    def test_boundary_conditions_require_a_list_of_tuples(self):
        with self.assertRaisesRegex(TypeError, "list of tuples"):
            create_grid((0, 2), (0, 2), 1, {"left": 1, "right": 2, "bottom": 3, "top": 4})
        with self.assertRaisesRegex(TypeError, "condition, value"):
            create_grid((0, 2), (0, 2), 1, [(None, 0, 1)])

    def test_rejects_invalid_predicates(self):
        for condition, message in ((0, "callable"), (lambda x, y: x, "Boolean mask")):
            with self.subTest(condition=condition), self.assertRaisesRegex(TypeError, message):
                create_grid((0, 2), (0, 2), 1, [(condition, 1)])
        with self.assertRaisesRegex(ValueError, "at least one grid point"):
            create_grid((0, 2), (0, 2), 1, [(lambda x, y: np.isclose(y, 0.5), 1)])

    def test_checks_finiteness_after_applying_conditions(self):
        exterior = lambda x, y: (x != 1) | (y != 1)
        with self.assertRaisesRegex(ValueError, "finite"):
            create_grid((0, 2), (0, 2), 1, [(exterior, 0)], initial_guess=np.nan)
        with self.assertRaisesRegex(ValueError, "finite"):
            create_grid((0, 2), (0, 2), 1, [(exterior, np.inf)])
        potential, _ = create_grid((0, 2), (0, 2), 1, [(exterior, np.inf), (exterior, 0)])
        np.testing.assert_array_equal(potential, np.zeros((3, 3)))

    def test_requires_at_least_three_points_on_each_axis(self):
        for x_bounds, y_bounds in (((0, 1), (0, 2)), ((0, 2), (0, 1))):
            with (
                self.subTest(x=x_bounds, y=y_bounds),
                self.assertRaisesRegex(ValueError, "at least three grid points"),
            ):
                create_grid(x_bounds, y_bounds, 1, [])

    def test_rejects_invalid_spacing(self):
        for spacing in (0, -1, float("inf"), float("nan")):
            with self.subTest(spacing=spacing), self.assertRaises(ValueError):
                create_grid((0, 2), (0, 2), spacing, [])

    def test_rejects_invalid_or_nondivisible_bounds(self):
        cases = (
            ((2, 0), (0, 2)),
            ((0, 2), (1, 1)),
            ((0, float("inf")), (0, 2)),
            ((0, 2), (float("nan"), 2)),
            ((0, 1.5), (0, 2)),
            ((0, 2), (0, 1.5)),
        )
        for x_bounds, y_bounds in cases:
            with self.subTest(x=x_bounds, y=y_bounds), self.assertRaises(ValueError):
                create_grid(x_bounds, y_bounds, 1, [])
