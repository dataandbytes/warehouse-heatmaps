"""Turn floor positions into a heatmap of where workers spend their time.

Accepts a C3D file, or the CSV written by extract_root_positions.py:

    python src/generate_heatmap.py data/sample_warehouse.c3d --bounds 0 30 0 20
"""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

if __name__ == "__main__":
    matplotlib.use("Agg")  # the command line only writes files

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import PowerNorm
from scipy import ndimage

from extract_root_positions import add_c3d_arguments, extract_root_positions

BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
INK, MUTED, EMPTY = "#191919", "#666666", "#f4f4f4"


@dataclass
class Occupancy:
    """Worker-seconds per floor cell. Arrays are indexed [x, y]."""

    raw: np.ndarray
    smooth: np.ndarray
    x_edges: np.ndarray
    y_edges: np.ndarray
    outside_s: float  # tracked time that fell outside the bounds

    @property
    def cell_area(self):
        return (self.x_edges[1] - self.x_edges[0]) * (self.y_edges[1] - self.y_edges[0])

    @property
    def utilization(self):
        """Fraction of floor cells that any worker entered."""
        return float((self.raw > 0).mean())


def load_positions(path, **c3d_options):
    if Path(path).suffix.lower() == ".c3d":
        return extract_root_positions(path, **c3d_options)
    positions = pd.read_csv(path)
    missing = {"subject", "time_s", "x_m", "y_m"} - set(positions.columns)
    if missing:
        raise ValueError(f"{path} lacks columns: {', '.join(sorted(missing))}")
    return positions


def compute_occupancy(positions, cell_m=0.5, smooth_m=0.5, bounds=None):
    """Sum the time spent in each cell of a grid over the floor.

    bounds is (x_min, x_max, y_min, y_max) in metres; the default is the
    extent of the data. The grid grows to a whole number of cells if needed.
    smooth_m is the standard deviation of the Gaussian blur, 0 for none.
    """
    if cell_m <= 0 or smooth_m < 0:
        raise ValueError("Cell size must be positive and smoothing not negative")
    steps = positions.groupby("subject")["time_s"].diff()
    dt = steps.median()
    if not dt > 0:
        raise ValueError("Need at least two frames with increasing times")
    tracked = positions.dropna(subset=["x_m", "y_m"])
    if tracked.empty:
        raise ValueError("No tracked positions to plot")
    x, y = tracked["x_m"].to_numpy(), tracked["y_m"].to_numpy()

    if bounds is None:
        bounds = [f(v / cell_m) * cell_m for v in (x, y)
                  for f in (lambda a: np.floor(a.min()), lambda a: np.floor(a.max()) + 1)]
    x_min, x_max, y_min, y_max = bounds
    if x_max <= x_min or y_max <= y_min:
        raise ValueError("Bounds must be x_min x_max y_min y_max, with min < max")

    def edges(low, high):
        cells = int(np.ceil((high - low) / cell_m - 1e-9))
        return low + cell_m * np.arange(cells + 1)

    x_edges, y_edges = edges(x_min, x_max), edges(y_min, y_max)
    counts, _, _ = np.histogram2d(x, y, bins=[x_edges, y_edges])
    raw = counts * dt
    # 'reflect' keeps the total time unchanged at the walls.
    smooth = ndimage.gaussian_filter(raw, smooth_m / cell_m, mode="reflect")
    return Occupancy(raw, smooth, x_edges, y_edges, float((len(x) - counts.sum()) * dt))


def find_hotspots(occupancy, top_fraction=0.05, limit=5):
    """Find connected areas made of the busiest cells, longest dwell first.

    top_fraction is the share of visited cells that counts as busy.
    """
    visited = occupancy.raw > 0
    columns = ["x_m", "y_m", "area_m2", "dwell_s", "share"]
    if not visited.any():
        return pd.DataFrame(columns=columns)
    threshold = np.quantile(occupancy.smooth[visited], 1 - top_fraction)
    regions, count = ndimage.label(occupancy.smooth >= threshold, structure=np.ones((3, 3)))
    total = occupancy.raw.sum()
    x_mid = (occupancy.x_edges[:-1] + occupancy.x_edges[1:]) / 2
    y_mid = (occupancy.y_edges[:-1] + occupancy.y_edges[1:]) / 2
    rows = []
    for region in range(1, count + 1):
        i, j = np.nonzero(regions == region)
        weight = occupancy.smooth[i, j]
        dwell = occupancy.raw[i, j].sum()
        rows.append((np.average(x_mid[i], weights=weight),
                     np.average(y_mid[j], weights=weight),
                     len(i) * occupancy.cell_area, dwell, dwell / total))
    table = pd.DataFrame(rows, columns=columns).sort_values("dwell_s", ascending=False)
    table = table.head(limit).reset_index(drop=True)
    table.index += 1
    return table


def summarize_travel(positions, step_s=1.0, walking_speed=0.5):
    """Distance walked and share of tracked time spent walking, per worker.

    Speed is measured over step_s seconds so that body sway and marker noise
    do not count as travel. A step slower than walking_speed (m/s) is standing.
    """
    rows = {}
    for subject, table in positions.groupby("subject"):
        dt = table["time_s"].diff().median()
        every = max(1, int(round(step_s / dt)))
        steps = table[["x_m", "y_m"]].iloc[::every].diff().dropna()
        distance = np.hypot(steps["x_m"], steps["y_m"])
        walking = distance / (every * dt) >= walking_speed
        rows[subject] = {
            "distance_m": distance[walking].sum(),
            "walking_share": walking.mean() if len(walking) else np.nan,
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def plot_heatmap(occupancy, hotspots=None, title="Warehouse floor occupancy", ax=None):
    """Draw the heatmap, numbering any hotspots, and return the figure."""
    if ax is None:
        width = np.ptp(occupancy.x_edges)
        height = np.ptp(occupancy.y_edges)
        _, ax = plt.subplots(
            figsize=(10, float(np.clip(8.5 * height / width + 1.2, 3.5, 12))),
            layout="constrained")
    cmap = sns.blend_palette(BLUES, as_cmap=True).with_extremes(bad=EMPTY)
    # Blur spills into cells nobody entered. Leave those blank, so that blank
    # means unused and matches the utilization figure.
    shown = np.ma.masked_where(occupancy.raw == 0, occupancy.smooth)
    mesh = ax.pcolormesh(
        occupancy.x_edges, occupancy.y_edges, shown.T, cmap=cmap,
        # Square-root scale: otherwise workstations wash out the aisles.
        norm=PowerNorm(0.5, vmin=0, vmax=occupancy.smooth.max()), rasterized=True)
    bar = ax.figure.colorbar(mesh, ax=ax, shrink=0.85, pad=0.02)
    bar.set_label("Worker-seconds per cell (square-root scale; blank = never entered)", color=MUTED)
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=MUTED)

    if hotspots is not None:
        for number, spot in hotspots.iterrows():
            ax.annotate(str(number), (spot.x_m, spot.y_m), ha="center", va="center",
                        fontsize=9, fontweight="bold", color=INK,
                        bbox={"boxstyle": "circle,pad=0.3", "fc": "white", "ec": INK})

    ax.set_aspect("equal")
    ax.set_title(title, loc="left", color=INK, fontweight="bold")
    ax.set_xlabel("x (m)", color=MUTED)
    ax.set_ylabel("y (m)", color=MUTED)
    ax.tick_params(colors=MUTED, length=0)
    sns.despine(ax=ax, left=True, bottom=True)
    return ax.figure


def main(argv=None):
    parser = argparse.ArgumentParser(description="Heatmap of warehouse floor occupancy.")
    parser.add_argument("input", type=Path, help="C3D file, or CSV of extracted positions")
    parser.add_argument("-o", "--output", type=Path, default=Path("heatmap_output.png"))
    parser.add_argument("--cell", type=float, default=0.5, metavar="METRES",
                        help="grid cell size (default: %(default)s)")
    parser.add_argument("--smooth", type=float, default=0.5, metavar="METRES",
                        help="Gaussian blur, 0 for none (default: %(default)s)")
    parser.add_argument("--bounds", type=float, nargs=4,
                        metavar=("X_MIN", "X_MAX", "Y_MIN", "Y_MAX"),
                        help="floor extent in metres (default: extent of the data)")
    parser.add_argument("--title", default="Warehouse floor occupancy")
    add_c3d_arguments(parser)
    args = parser.parse_args(argv)
    try:
        positions = load_positions(args.input, markers=args.markers, up=args.up,
                                   units=args.units, max_gap_s=args.max_gap)
        occupancy = compute_occupancy(positions, args.cell, args.smooth, args.bounds)
    except (OSError, ValueError) as error:
        sys.exit(f"error: {error}")
    if not occupancy.raw.any():
        sys.exit("error: every tracked position is outside --bounds")

    hotspots = find_hotspots(occupancy)
    plot_heatmap(occupancy, hotspots, args.title).savefig(args.output, dpi=200)

    basis = "the given bounds" if args.bounds else "the extent of the data; set --bounds for the real floor"
    print(f"Tracked time: {occupancy.raw.sum() / 60:.1f} worker-minutes")
    print(f"Floor used:   {occupancy.utilization:.1%} of {occupancy.raw.size} cells ({basis})")
    if occupancy.outside_s:
        print(f"Warning: {occupancy.outside_s:.1f} worker-seconds fell outside the bounds")
    print("\nTravel per worker:")
    print(summarize_travel(positions).to_string(formatters={
        "distance_m": "{:.0f}".format, "walking_share": "{:.0%}".format}))
    print("\nHotspots (numbered on the heatmap):")
    print(hotspots.to_string(formatters={
        "x_m": "{:.1f}".format, "y_m": "{:.1f}".format, "area_m2": "{:.1f}".format,
        "dwell_s": "{:.0f}".format, "share": "{:.1%}".format}))
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
