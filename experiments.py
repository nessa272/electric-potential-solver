"""Run electrostatic solver experiments and save their figures."""

from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from numba import config

from benchmarks import analytical_2d_a, analytical_3d_a
from grid import create_grid
from plotting import plot_potential_comparison, plot_potential_slices, plot_residual_history
from solvers import (
    gauss_seidel, jacobi, parallel_jacobi, parallel_red_black_gauss_seidel, red_black_gauss_seidel,
)

DEFAULT_THREADS = min(4, config.NUMBA_NUM_THREADS)


def _compare_solvers(initial, fixed_mask, tol, max_iter, num_threads):
    histories = {}
    elapsed_times = {}
    solvers = (
        ("Jacobi", jacobi, ()),
        ("Gauss–Seidel", gauss_seidel, ()),
        ("Red–black Gauss–Seidel", red_black_gauss_seidel, ()),
        ("Parallel Jacobi", parallel_jacobi, (num_threads,)),
        ("Parallel red–black Gauss–Seidel", parallel_red_black_gauss_seidel, (num_threads,)),
    )
    for name, solver, extra_args in solvers:
        # Warm up the residual and one sweep with the same array types and thread count.
        solver(initial, 0.0, 1, fixed_mask, *extra_args)
        timestamps = []

        def record_time():
            timestamps.append(perf_counter())

        start = perf_counter()
        final, iterations, converged, history = solver(
            initial, tol, max_iter, fixed_mask, *extra_args, on_residual=record_time,
        )
        total_time = perf_counter() - start
        histories[name] = history
        elapsed_times[name] = [stamp - start for stamp in timestamps]
        if solver is jacobi:
            jacobi_final = final
        print(f"{name}: {iterations} iterations, final residual {history[-1]:.8g} V, "
              f"converged: {converged}, elapsed: {total_time:.6f} s")
    return jacobi_final, histories, elapsed_times


def _save_resolution_histories(histories, label, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True, layout="constrained")
    for ax, scale in zip(axes, ("log", "linear")):
        plot_residual_history(histories, title=f"Residual history ({scale} scale)", yscale=scale, ax=ax)
    fig.suptitle(label)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _save_resolution_comparison(histories_by_resolution, path):
    (low_label, low_histories), (high_label, high_histories) = histories_by_resolution.items()
    series = {}
    for solver, low_history in low_histories.items():
        series[f"{solver} (low res)"] = low_history
        series[f"{solver} (high res)"] = high_histories[solver]

    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    plot_residual_history(series, title=f"{low_label} vs. {high_label}", ax=ax)
    lines = ax.get_lines()
    for low_line, high_line in zip(lines[::2], lines[1::2]):
        high_line.set(color=low_line.get_color(), linestyle="--")
    ax.legend()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _save_residual_times(histories_by_panel, times_by_panel, path, *, sharex=False, title_prefixes=None):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=sharex, sharey=True, layout="constrained")
    for index, (ax, (label, histories)) in enumerate(zip(axes, histories_by_panel.items())):
        title = label if title_prefixes is None else f"{title_prefixes[index]} ({label})"
        plot_residual_history(
            histories, title=title, ax=ax, elapsed_times=times_by_panel[label],
        )
    if sharex:
        longest = max(times[-1] for panel in times_by_panel.values() for times in panel.values())
        axes[0].set_xlim(0, 1.05 * longest)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def example_2d_a(spacing=0.1, tol=1e-6, max_iter=1000, *, num_threads=DEFAULT_THREADS):
    """Compare five solvers on a unit square with a 4 V left boundary."""
    bounds = (0.0, 1.0)
    left_potential = 4.0
    conditions = [
        (lambda x, y: np.isclose(x, 1) | np.isclose(y, 0) | np.isclose(y, 1), 0.0),
        (lambda x, y: np.isclose(x, 0), left_potential),
    ]
    output_dir = Path(__file__).resolve().parent / "results" / "example_2d_a"
    output_dir.mkdir(parents=True, exist_ok=True)

    histories_by_resolution = {}
    serial_histories_by_resolution = {}
    times_by_resolution = {}
    for h, suffix in ((spacing, ""), (spacing / 2, "_2x")):
        initial, fixed_mask = create_grid(bounds, bounds, h, conditions)
        ny, nx = initial.shape
        label = f"{nx} × {ny}, h = {h:.6g}"
        print(label)
        jacobi_final, histories, times = _compare_solvers(initial, fixed_mask, tol, max_iter, num_threads)
        histories_by_resolution[label] = histories
        times_by_resolution[label] = times
        serial_histories = {name: history for name, history in histories.items()
                            if not name.startswith("Parallel")}
        serial_histories_by_resolution[label] = serial_histories

        x, y = np.meshgrid(np.linspace(*bounds, nx), np.linspace(*bounds, ny), sparse=True)
        analytical = analytical_2d_a(x, y, a=bounds[1], b=bounds[1], v0=left_potential)
        fig, _ = plot_potential_comparison(
            (initial, jacobi_final, analytical), bounds, bounds, ("Initial", "Jacobi", "Analytical"),
        )
        fig.suptitle(label)
        fig.savefig(output_dir / f"2d_a_potential_comparison{suffix}.png", dpi=150)
        plt.close(fig)
        _save_resolution_histories(serial_histories, label, output_dir / f"2d_a_residual_history{suffix}.png")
    _save_resolution_comparison(serial_histories_by_resolution, output_dir / "2d_a_residual_comparison.png")
    _save_residual_times(histories_by_resolution, times_by_resolution, output_dir / "2d_a_residual_vs_time.png",
                         title_prefixes=("Low resolution", "High resolution"))
    print(f"Figures saved to {output_dir}")


def _create_3d_a_grid(side_length, top_potential, spacing):
    bounds = (0.0, side_length)
    conditions = [
        (lambda x, y, z: (x == 0) | (x == side_length) | (y == 0) |
         (y == side_length) | (z == 0), 0.0),
        (lambda x, y, z: z == side_length, top_potential),
    ]
    return create_grid(bounds, bounds, spacing, conditions, z_bounds=bounds)


def example_3d_a(side_length=1.0, top_potential=4.0, spacing=0.1, tol=1e-6, max_iter=1000,
                 *, num_threads=DEFAULT_THREADS):
    """Compare five solvers on a cube with five grounded faces and a fixed top."""
    bounds = (0.0, side_length)
    output_dir = Path(__file__).resolve().parent / "results" / "example_3d_a"
    output_dir.mkdir(parents=True, exist_ok=True)

    histories_by_resolution = {}
    serial_histories_by_resolution = {}
    times_by_resolution = {}
    for h, suffix in ((spacing, ""), (spacing / 2, "_2x")):
        initial, fixed_mask = _create_3d_a_grid(side_length, top_potential, h)
        nz, ny, nx = initial.shape
        label = f"{nx} × {ny} × {nz}, h = {h:.6g}"
        print(label)
        jacobi_final, histories, times = _compare_solvers(initial, fixed_mask, tol, max_iter, num_threads)
        histories_by_resolution[label] = histories
        times_by_resolution[label] = times
        serial_histories = {name: history for name, history in histories.items()
                            if not name.startswith("Parallel")}
        serial_histories_by_resolution[label] = serial_histories

        z, y, x = np.meshgrid(
            np.linspace(*bounds, nz), np.linspace(*bounds, ny), np.linspace(*bounds, nx),
            indexing="ij", sparse=True,
        )
        analytical = analytical_3d_a(x, y, z, a=side_length, v0=top_potential)
        fig, _ = plot_potential_slices(
            {"Initial": initial, "Jacobi": jacobi_final, "Analytical": analytical},
            bounds, bounds, bounds, include_3d=True,
        )
        fig.suptitle(label)
        fig.savefig(output_dir / f"3d_a_potential_slices{suffix}.png", dpi=150)
        plt.close(fig)
        _save_resolution_histories(serial_histories, label, output_dir / f"3d_a_residual_history{suffix}.png")
    _save_resolution_comparison(serial_histories_by_resolution, output_dir / "3d_a_residual_comparison.png")
    _save_residual_times(histories_by_resolution, times_by_resolution, output_dir / "3d_a_residual_vs_time.png",
                         title_prefixes=("Low resolution", "High resolution"))
    print(f"Figures saved to {output_dir}")


def example_3d_a_5x(side_length=1.0, top_potential=4.0, spacing=0.02, tol=1e-6, max_iter=1000,
                    *, thread_counts=(4, 8)):
    """Compare all five solvers on the 5× finer cube using two thread counts."""
    low_threads, high_threads = thread_counts
    if not 1 <= low_threads < high_threads <= config.NUMBA_NUM_THREADS:
        raise ValueError(f"Specify two increasing thread counts up to {config.NUMBA_NUM_THREADS}.")

    initial, fixed_mask = _create_3d_a_grid(side_length, top_potential, spacing)
    nz, ny, nx = initial.shape
    histories_by_panel = {}
    times_by_panel = {}
    for num_threads in (low_threads, high_threads):
        label = f"{num_threads} threads ({nx} × {ny} × {nz}, h = {spacing:.6g})"
        print(label)
        _, histories, times = _compare_solvers(initial, fixed_mask, tol, max_iter, num_threads)
        histories_by_panel[label] = histories
        times_by_panel[label] = times

    output_dir = Path(__file__).resolve().parent / "results" / "example_3d_a_5x"
    output_dir.mkdir(parents=True, exist_ok=True)
    _save_residual_times(histories_by_panel, times_by_panel, output_dir / "3d_a_5x_residual_vs_time.png",
                         sharex=True)
    print(f"Figures saved to {output_dir}")
