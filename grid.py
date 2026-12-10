"""Construction of uniform Cartesian potential grids."""

from math import isclose, isfinite

import numpy as np


def _axis_coordinates(bounds, spacing):
    lower, upper = bounds
    if not (isfinite(lower) and isfinite(upper) and lower < upper):
        raise ValueError("Axis bounds must be finite and strictly increasing.")

    intervals = (upper - lower) / spacing
    if not isfinite(intervals):
        raise ValueError("Axis length divided by spacing must be finite.")
    count = round(intervals)
    if count < 1 or not isclose(intervals, count, rel_tol=0, abs_tol=1e-9):
        raise ValueError("Each axis length must be a positive multiple of spacing.")
    if count < 2:
        raise ValueError("Each axis must have at least three grid points.")
    return np.linspace(lower, upper, count + 1, dtype=np.float64)


def create_grid(x_bounds, y_bounds, spacing, boundary_conditions, initial_guess=0.0, *, z_bounds=None):
    """Return (potential, fixed_mask), indexed by [y, x] or [z, y, x].

    Provide a list of (condition, value) tuples. Each condition takes the
    coordinate arrays (x, y), or (x, y, z) when z_bounds is supplied, and
    returns a Boolean mask broadcastable to the
    grid shape. Each mask must select at least one point. Use np.isclose for
    coordinate comparisons, such as lambda x, y: np.isclose(y, 0.3).
    Callables receive the full coordinate arrays and should treat them as
    read-only. The initial guess and prescribed values may be scalars or
    callables whose results broadcast to the grid shape.

    The grid includes both endpoints and has at least three points per axis.
    Conditions must cover the outer boundary and may fix interior points.
    Later conditions take precedence. The returned potential is finite, and
    fixed_mask is True wherever a condition sets the potential.
    """
    if not isfinite(spacing) or spacing <= 0:
        raise ValueError("Spacing must be finite and positive.")
    if not isinstance(boundary_conditions, list):
        raise TypeError("Boundary conditions must be a list of tuples.")

    x = _axis_coordinates(x_bounds, spacing)
    y = _axis_coordinates(y_bounds, spacing)
    if z_bounds is None:
        coordinates = np.meshgrid(x, y, indexing="xy", copy=False)
    else:
        z = _axis_coordinates(z_bounds, spacing)
        z, y, x = np.meshgrid(z, y, x, indexing="ij", copy=False)
        coordinates = (x, y, z)
    potential = np.empty(coordinates[0].shape, dtype=np.float64)
    potential[:] = initial_guess(*coordinates) if callable(initial_guess) else initial_guess
    fixed_mask = np.zeros(potential.shape, dtype=bool)

    for entry in boundary_conditions:
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise TypeError("Each boundary condition must be a (condition, value) tuple.")
        condition, value = entry
        if not callable(condition):
            raise TypeError("Each condition must be callable.")
        selected = np.asarray(condition(*coordinates))
        if selected.dtype != np.dtype(bool):
            raise TypeError("Each condition must return a Boolean mask.")
        selected = np.broadcast_to(selected, potential.shape)
        if not selected.any():
            raise ValueError("Each condition must select at least one grid point.")
        np.copyto(potential, value(*coordinates) if callable(value) else value, where=selected)
        fixed_mask |= selected

    for axis in range(potential.ndim):
        faces = np.swapaxes(fixed_mask, 0, axis)
        if not (faces[0].all() and faces[-1].all()):
            raise ValueError("Boundary conditions must cover the entire outer boundary.")
    if not np.isfinite(potential).all():
        raise ValueError("Final potentials must be finite.")

    return potential, fixed_mask
