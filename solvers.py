"""Matrix-free solvers for 2D and 3D Laplace problems with fixed potentials.

The exterior and all points in fixed_mask retain their initial potentials.
Each solver returns the potential, iteration count, convergence status, and
residual history.
Each solver accepts an optional no-argument on_residual callback. It runs
once after recording each residual, including the initial and final checks.
"""

from math import isfinite
from operator import index

import numpy as np
from numba import config, get_num_threads, njit, prange, set_num_threads


_ALL_POINTS = (-1,)
_RED_THEN_BLACK = (0, 1)


def _prepare_solver(V, tol, max_iter, fixed_mask):
    if not isfinite(tol) or tol < 0:
        raise ValueError("Tolerance must be finite and nonnegative.")
    max_iter = index(max_iter)
    if max_iter < 0:
        raise ValueError("Maximum iterations must be nonnegative.")

    potential = np.array(V, dtype=np.float64, order="C", copy=True)
    if potential.ndim not in (2, 3) or min(potential.shape) < 3:
        raise ValueError("V must be a 2D or 3D grid with at least three grid points on each axis.")
    if not np.isfinite(potential).all():
        raise ValueError("V must contain only finite potentials.")
    fixed_mask = np.asarray(fixed_mask)
    if fixed_mask.dtype != np.dtype(bool) or fixed_mask.shape != potential.shape:
        raise ValueError("fixed_mask must be a Boolean array with the same shape as V.")
    return potential, max_iter, fixed_mask


@njit(inline="always")
def _average(V, z, y, x, weight, is_3d):
    average = (
        weight * V[z, y - 1, x]
        + weight * V[z, y + 1, x]
        + weight * V[z, y, x - 1]
        + weight * V[z, y, x + 1]
    )
    if is_3d:
        average += weight * V[z - 1, y, x]
        average += weight * V[z + 1, y, x]
    return average


@njit
def _residual(V, fixed):
    depth, rows, cols = V.shape
    z_start = int(depth > 1)
    weight = 1.0 / (4 + 2 * z_start)
    residual = 0.0
    for z in range(z_start, depth - z_start):
        for y in range(1, rows - 1):
            for x in range(1, cols - 1):
                if not fixed[z, y, x]:
                    average = _average(V, z, y, x, weight, z_start != 0)
                    delta = abs(V[z, y, x] - average)
                    if np.isnan(delta):
                        return delta
                    residual = max(residual, delta)
    return residual


@njit(inline="always")
def _update_row(source, target, fixed, z, y, color, weight, is_3d):
    if color < 0:
        first_x, step = 1, 1
    else:
        first_x, step = 1 + (color - z - y - 1) % 2, 2
    for x in range(first_x, source.shape[2] - 1, step):
        if not fixed[z, y, x]:
            target[z, y, x] = _average(source, z, y, x, weight, is_3d)


@njit
def _serial_sweep(source, target, fixed, color):
    depth, rows, _ = source.shape
    z_start = int(depth > 1)
    weight = 1.0 / (4 + 2 * z_start)
    for z in range(z_start, depth - z_start):
        for y in range(1, rows - 1):
            _update_row(source, target, fixed, z, y, color, weight, z_start != 0)


@njit(parallel=True)
def _parallel_sweep(source, target, fixed, color):
    depth, rows, _ = source.shape
    z_start = int(depth > 1)
    weight = 1.0 / (4 + 2 * z_start)
    interior_rows = rows - 2
    for row in prange((depth - 2 * z_start) * interior_rows):
        layer, offset = divmod(np.int64(row), interior_rows)
        _update_row(source, target, fixed, z_start + layer, 1 + offset, color, weight, z_start != 0)


def jacobi(V, tol, max_iter, fixed_mask, *, on_residual=None):
    """Solve with serial Jacobi, using a separate buffer for each sweep."""
    return _solve(V, tol, max_iter, fixed_mask, _serial_sweep, _ALL_POINTS, True, on_residual)


def gauss_seidel(V, tol, max_iter, fixed_mask, *, on_residual=None):
    """Solve with serial Gauss–Seidel, updating free points in row-major order."""
    return _solve(V, tol, max_iter, fixed_mask, _serial_sweep, _ALL_POINTS, False, on_residual)


def red_black_gauss_seidel(V, tol, max_iter, fixed_mask, *, on_residual=None):
    """Solve with serial red–black Gauss–Seidel, updating even points first."""
    return _solve(V, tol, max_iter, fixed_mask, _serial_sweep, _RED_THEN_BLACK, False, on_residual)


def parallel_jacobi(V, tol, max_iter, fixed_mask, num_threads, *, on_residual=None):
    """Solve with Jacobi, distributing independent rows across Numba threads."""
    return _solve_parallel(V, tol, max_iter, fixed_mask, num_threads, _ALL_POINTS, True, on_residual)


def parallel_red_black_gauss_seidel(V, tol, max_iter, fixed_mask, num_threads, *, on_residual=None):
    """Solve with red–black Gauss–Seidel, parallelizing each color in turn."""
    return _solve_parallel(V, tol, max_iter, fixed_mask, num_threads, _RED_THEN_BLACK, False, on_residual)


def _solve_parallel(V, tol, max_iter, fixed_mask, num_threads, colors, double_buffer, on_residual):
    num_threads = index(num_threads)
    if not 1 <= num_threads <= config.NUMBA_NUM_THREADS:
        raise ValueError(f"num_threads must be between 1 and {config.NUMBA_NUM_THREADS}.")
    previous = get_num_threads()
    set_num_threads(num_threads)
    try:
        return _solve(V, tol, max_iter, fixed_mask, _parallel_sweep, colors, double_buffer, on_residual)
    finally:
        set_num_threads(previous)


def _solve(V, tol, max_iter, fixed_mask, sweep, colors, double_buffer, on_residual):
    potential, max_iter, fixed_mask = _prepare_solver(V, tol, max_iter, fixed_mask)
    shape = potential.shape
    if potential.ndim == 2:
        # A singleton z axis lets both dimensions use the same kernels.
        potential = potential[None, ...]
        fixed_mask = fixed_mask[None, ...]
    target = potential.copy() if double_buffer else potential
    residual_history = []

    for iterations in range(max_iter + 1):
        residual = _residual(potential, fixed_mask)
        residual_history.append(residual)
        if on_residual is not None:
            on_residual()
        converged = residual <= tol
        if converged or iterations == max_iter:
            return potential.reshape(shape), iterations, converged, residual_history

        for color in colors:
            # A parallel sweep joins all workers before the next color starts.
            sweep(potential, target, fixed_mask, color)
        if double_buffer:
            potential, target = target, potential
