"""Reusable figures for potential grids and convergence histories."""

from collections.abc import Mapping

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np


def _draw_potential(ax, potential, x_bounds, y_bounds, title, norm):
    rows, cols = potential.shape
    xmin, xmax = x_bounds
    ymin, ymax = y_bounds
    # Grid nodes include the endpoints. Center the pixels on those nodes.
    half_dx = (xmax - xmin) / (2 * (cols - 1)) if cols > 1 else 0
    half_dy = (ymax - ymin) / (2 * (rows - 1)) if rows > 1 else 0
    image = ax.imshow(
        potential,
        origin="lower",
        extent=(xmin - half_dx, xmax + half_dx, ymin - half_dy, ymax + half_dy),
        interpolation="nearest",
        norm=norm,
    )
    ax.set(xlim=x_bounds, ylim=y_bounds, xlabel="x", ylabel="y", title=title)
    return image


def plot_potential_2d(potential, x_bounds, y_bounds, *, vmin=None, vmax=None, title="Potential"):
    """Return (figure, axes) for one [y, x] grid on the given physical bounds."""
    potential = np.asarray(potential)
    if potential.ndim != 2 or not potential.size:
        raise ValueError("Potential must be a nonempty 2D grid.")
    fig, ax = plt.subplots(layout="constrained")
    image = _draw_potential(ax, potential, x_bounds, y_bounds, title, Normalize(vmin, vmax))
    fig.colorbar(image, ax=ax, label="Potential (V)")
    return fig, ax


def plot_residual_history(residual_history, *, title="Residual history", yscale="log", ax=None,
                          elapsed_times=None):
    """Plot one history or a mapping of labels to histories starting at zero.

    Return (figure, axes). Use yscale="linear" to include exact zeros.
    On the log scale, zeros are omitted and counted in a plot note.
    Supply ax to draw into an existing subplot.
    For a labeled history, supply elapsed_times with matching labels and
    one elapsed time in seconds per residual to plot against wall time.
    """
    labeled = isinstance(residual_history, Mapping)
    histories = residual_history if labeled else {None: residual_history}
    series = {label: np.asarray(values, dtype=float) for label, values in histories.items()}
    if any(values.ndim != 1 or np.any(values < 0) for values in series.values()):
        raise ValueError("Each residual history must be a 1D sequence of nonnegative values.")

    if ax is None:
        _, ax = plt.subplots(layout="constrained")
    ax.set(yscale=yscale, xlabel="Iteration" if elapsed_times is None else "Elapsed time (s)",
           ylabel="Residual", title=title)
    zero_count = 0
    for label, values in series.items():
        if yscale == "log":
            zeros = values == 0
            zero_count += int(zeros.sum())
            values = np.where(zeros, np.nan, values)
        x = range(values.size) if elapsed_times is None else elapsed_times[label]
        ax.plot(x, values, label=label)
    longest = max((values.size for values in series.values()), default=0)
    if elapsed_times is not None:
        ax.set_xlim(left=0)
    elif longest:
        ax.set_xlim(-0.5, longest - 0.5)
    if labeled and series:
        ax.legend()
    if zero_count:
        ax.text(0.02, 0.02, f"Zero residuals omitted: {zero_count}",
                transform=ax.transAxes, ha="left", va="bottom")
    return ax.get_figure(), ax


def plot_potential_comparison(
    potentials, x_bounds, y_bounds, titles, *, vmin=None, vmax=None, axes=None
):
    """Return (figure, axes array) for [y, x] grids on common physical bounds.

    Supply one title per grid. Unspecified color limits span all grids.
    Supply axes from one figure to use an existing subplot layout.
    """
    potentials = [np.asarray(potential) for potential in potentials]
    titles = list(titles)
    if not potentials or len(potentials) != len(titles):
        raise ValueError("Provide at least one potential grid and one title per grid.")
    if any(potential.ndim != 2 or not potential.size for potential in potentials):
        raise ValueError("Each potential must be a nonempty 2D grid.")
    if vmin is None:
        vmin = min(potential.min() for potential in potentials)
    if vmax is None:
        vmax = max(potential.max() for potential in potentials)
    norm = Normalize(vmin, vmax)

    if axes is None:
        _, panels = plt.subplots(
            1, len(potentials), squeeze=False, figsize=(4 * len(potentials) + 1, 4),
            layout="constrained",
        )
        axes = panels[0]
    axes = np.asarray(axes)
    if axes.size != len(potentials):
        raise ValueError("Provide one subplot per potential grid.")
    fig = axes.flat[0].get_figure()
    if any(ax.get_figure() is not fig for ax in axes.flat):
        raise ValueError("All subplots must belong to the same figure.")
    for ax, potential, title in zip(axes.flat, potentials, titles):
        image = _draw_potential(ax, potential, x_bounds, y_bounds, title, norm)
    fig.colorbar(image, ax=axes, label="Potential (V)")
    return fig, axes


def _draw_volume_planes(ax, planes, bounds, norm, cmap):
    """Draw node-centered heatmap cells on planes at fixed coordinates."""
    polygons = []
    values = []
    for plane, (horizontal, vertical, normal), position in planes:
        rows, cols = plane.shape
        x = np.linspace(*bounds[horizontal], cols)
        y = np.linspace(*bounds[vertical], rows)
        x_edges = np.r_[x[0], (x[:-1] + x[1:]) / 2, x[-1]]
        y_edges = np.r_[y[0], (y[:-1] + y[1:]) / 2, y[-1]]
        u, v = np.meshgrid(x_edges, y_edges)
        vertices = np.empty(u.shape + (3,))
        vertices[..., horizontal] = u
        vertices[..., vertical] = v
        vertices[..., normal] = position
        cells = np.stack(
            (vertices[:-1, :-1], vertices[:-1, 1:], vertices[1:, 1:], vertices[1:, :-1]),
            axis=2,
        )
        polygons.append(cells.reshape(-1, 4, 3))
        values.append(plane.ravel())

    ax.add_collection3d(Poly3DCollection(
        np.concatenate(polygons), facecolors=cmap(norm(np.concatenate(values))),
        linewidths=0, antialiased=False,
    ))
    ax.set(xlim=bounds[0], ylim=bounds[1], zlim=bounds[2], xlabel="x", ylabel="y", zlabel="z")
    ax.set_box_aspect([upper - lower for lower, upper in bounds], zoom=0.85)


def plot_potential_slices(
    potentials, x_bounds, y_bounds, z_bounds, *, vmin=None, vmax=None, include_3d=False
):
    """Plot central xy, xz, and yz slices for a mapping of titles to [z, y, x] grids.

    Return (figure, axes array), with one row per grid and a shared colorbar.
    For an even number of points, use the grid plane just above the midpoint.
    Set include_3d to append exterior and intersecting slice views to each row.
    """
    volumes = {title: np.asarray(grid) for title, grid in potentials.items()}
    if not volumes or any(grid.ndim != 3 or min(grid.shape) < 2 for grid in volumes.values()):
        raise ValueError("Provide at least one 3D potential grid with two points per axis.")
    if vmin is None:
        vmin = min(grid.min() for grid in volumes.values())
    if vmax is None:
        vmax = max(grid.max() for grid in volumes.values())
    norm = Normalize(vmin, vmax)
    bounds = (x_bounds, y_bounds, z_bounds)
    axis_names = "xyz"
    columns = 5 if include_3d else 3
    fig = plt.figure(figsize=(3.6 * columns, 3.6 * len(volumes)), layout="constrained")
    layout = fig.add_gridspec(len(volumes), columns)
    axes = np.empty((len(volumes), columns), dtype=object)

    for row, (title, grid) in enumerate(volumes.items()):
        slices = []
        faces = []
        for column, (horizontal, vertical, normal) in enumerate(((0, 1, 2), (0, 2, 1), (1, 2, 0))):
            array_axis = 2 - normal
            size = grid.shape[array_axis]
            index = size // 2
            lower, upper = bounds[normal]
            position = lower + (upper - lower) * index / (size - 1)
            plane = np.take(grid, index, axis=array_axis)
            labels = axis_names[horizontal] + axis_names[vertical]
            ax = axes[row, column] = fig.add_subplot(layout[row, column])
            image = _draw_potential(
                ax, plane, bounds[horizontal], bounds[vertical],
                f"{title} {labels} ({axis_names[normal]} = {position:.4g})", norm,
            )
            ax.set(xlabel=labels[0], ylabel=labels[1], aspect="equal")
            if include_3d:
                orientation = (horizontal, vertical, normal)
                slices.append((plane, orientation, position))
                faces.extend(
                    (np.take(grid, edge, axis=array_axis), orientation, coordinate)
                    for edge, coordinate in ((0, lower), (-1, upper))
                )
        if include_3d:
            for column, (planes, label) in enumerate(((faces, "exterior"), (slices, "interior")), 3):
                ax = axes[row, column] = fig.add_subplot(layout[row, column], projection="3d")
                _draw_volume_planes(ax, planes, bounds, norm, image.get_cmap())
                ax.set_title(f"{title} {label}")
    fig.colorbar(image, ax=axes, label="Potential (V)")
    return fig, axes
