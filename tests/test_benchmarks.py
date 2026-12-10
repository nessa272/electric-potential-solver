import unittest

import numpy as np

from benchmarks import analytical_2d_a, analytical_3d_a


class AnalyticalSolutionsTests(unittest.TestCase):
    def test_rectangle_boundaries_and_reflection(self):
        a, b, v0 = 3.0, 2.0, -5.0
        x, y = np.meshgrid(np.linspace(0, a, 7), np.linspace(0, b, 5), sparse=True)
        potential = analytical_2d_a(x, y, a, b, v0)

        np.testing.assert_array_equal(potential[:, 0], v0)
        np.testing.assert_array_equal(potential[:, -1], 0)
        np.testing.assert_array_equal(potential[[0, -1], 1:], 0)
        np.testing.assert_allclose(potential, potential[::-1, :], atol=1e-12)

    def test_cube_boundaries_and_symmetries(self):
        a, v0 = 2.0, 7.0
        axis = np.linspace(0, a, 7)
        z, y, x = np.meshgrid(axis, axis, axis, indexing="ij", sparse=True)
        potential = analytical_3d_a(x, y, z, a, v0)

        np.testing.assert_array_equal(potential[-1], v0)
        np.testing.assert_array_equal(potential[0], 0)
        np.testing.assert_array_equal(potential[:-1, [0, -1], :], 0)
        np.testing.assert_array_equal(potential[:-1, :, [0, -1]], 0)
        np.testing.assert_allclose(potential, potential[:, ::-1, :], atol=1e-12)
        np.testing.assert_allclose(potential, potential[:, :, ::-1], atol=1e-12)
        np.testing.assert_allclose(potential, potential.swapaxes(1, 2), atol=1e-12)

    def test_first_modes_match_direct_formulas(self):
        expected_2d = 16 / np.pi * np.sin(np.pi * 0.3) * np.sinh(np.pi * 0.8) / np.sinh(np.pi)
        scale = np.sqrt(2) * np.pi
        expected_3d = (
            64 / np.pi**2 * np.sin(np.pi * 0.2) * np.sin(np.pi * 0.3)
            * np.sinh(scale * 0.4) / np.sinh(scale)
        )
        self.assertAlmostEqual(float(analytical_2d_a(0.2, 0.3, terms=1)), expected_2d)
        self.assertAlmostEqual(float(analytical_3d_a(0.2, 0.3, 0.4, terms=1)), expected_3d)

    def test_large_hyperbolic_arguments_remain_finite(self):
        with np.errstate(over="raise", invalid="raise"):
            wide = analytical_2d_a(0.1, 0.5, a=1000)
            cube = analytical_3d_a(0.2, 0.3, 0.998, terms=300)
        self.assertGreater(wide, 0)
        self.assertGreater(cube, 0)
