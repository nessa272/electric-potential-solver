"""Fourier-series reference solutions for the electrostatic examples."""

from operator import index

import numpy as np


def _odd_modes(terms):
    terms = index(terms)
    if terms < 1:
        raise ValueError("The number of Fourier terms must be positive.")
    return np.arange(1, 2 * terms, 2, dtype=float)


def _sinh_ratio(scale, fraction, remaining):
    """Evaluate sinh(scale * fraction) / sinh(scale) on the domain."""
    return (
        np.exp(-scale * remaining)
        * np.expm1(-2 * scale * fraction)
        / np.expm1(-2 * scale)
    )


def analytical_2d_a(x, y, a=1.0, b=1.0, v0=4.0, terms=50):
    """Evaluate the rectangle's left-face solution on broadcastable coordinates."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    modes = _odd_modes(terms)
    potential = np.zeros(np.broadcast(x, y).shape)
    fraction, remaining = (a - x) / a, x / a
    for n in modes:
        potential += np.sin(n * np.pi * (y / b)) / n * _sinh_ratio(
            n * np.pi * (a / b), fraction, remaining,
        )

    grounded = (x == a) | (y == 0) | (y == b)
    return np.where(x == 0, v0, np.where(grounded, 0.0, (4 / np.pi) * v0 * potential))


def analytical_3d_a(x, y, z, a=1.0, v0=4.0, terms=50):
    """Evaluate the cube's top-face solution on broadcastable coordinates."""
    x, y, z = (np.asarray(coord, dtype=float) for coord in (x, y, z))
    modes = _odd_modes(terms)
    potential = np.zeros(np.broadcast(x, y, z).shape)
    fraction, remaining = z / a, (a - z) / a
    x_modes = [np.sin(n * np.pi * (x / a)) / n for n in modes]
    y_modes = [np.sin(m * np.pi * (y / a)) / m for m in modes]
    for n, x_mode in zip(modes, x_modes):
        for m, y_mode in zip(modes, y_modes):
            scale = np.pi * np.sqrt(n * n + m * m)
            potential += x_mode * y_mode * _sinh_ratio(scale, fraction, remaining)

    grounded = (x == 0) | (x == a) | (y == 0) | (y == a) | (z == 0)
    return np.where(z == a, v0, np.where(grounded, 0.0, (16 / np.pi**2) * v0 * potential))
