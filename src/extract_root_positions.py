"""Extract each worker's floor position over time from a C3D motion-capture file.

The result is a tidy table with one row per worker per frame:

    subject, frame, time_s, x_m, y_m

x_m and y_m are metres on the warehouse floor, seen from above. They are NaN
where the worker was not tracked.

    python src/extract_root_positions.py data/sample_warehouse.c3d -o positions.csv
"""

import argparse
import sys
import warnings
from pathlib import Path

import c3d
import numpy as np
import pandas as pd

# Tried in order. The first set with a match is averaged to give the body's root.
ROOT_MARKER_SETS = [
    ("HIPS", "HIP", "ROOT", "PELVIS", "SACR"),
    ("LASI", "RASI", "LPSI", "RPSI", "LASIS", "RASIS", "LPSIS", "RPSIS"),
]

METRES_PER_UNIT = {
    "mm": 0.001, "millimeters": 0.001, "millimetres": 0.001,
    "cm": 0.01, "centimeters": 0.01, "centimetres": 0.01,
    "m": 1.0, "meters": 1.0, "metres": 1.0,
    "in": 0.0254, "inches": 0.0254,
    "ft": 0.3048, "feet": 0.3048,
}


def _string_param(reader, name):
    param = reader.get(name)
    return param.string_value.strip(" \x00") if param is not None else ""


def read_markers(path):
    """Read a C3D file.

    Returns (labels, points, rate_hz, metadata). points has shape
    (frames, markers, 3), in file units, with NaN for untracked samples.
    """
    with open(path, "rb") as handle:
        with warnings.catch_warnings():
            # Marker-only recordings are normal here.
            warnings.filterwarnings("ignore", message="No analog data")
            reader = c3d.Reader(handle)
        labels = [label.strip(" \x00") for label in reader.point_labels]
        rate = float(reader.point_rate)
        metadata = {
            "units": _string_param(reader, "POINT:UNITS"),
            "y_screen": _string_param(reader, "POINT:Y_SCREEN"),
        }
        frames = []
        for _, points, _ in reader.read_frames():
            xyz = points[:, :3].astype(float)
            xyz[points[:, 3] < 0] = np.nan  # negative residual: marker not seen
            frames.append(xyz)
    if not frames or not labels:
        raise ValueError(f"{path} contains no marker data")
    if rate <= 0:
        raise ValueError(f"{path} has an invalid frame rate ({rate})")
    points = np.stack(frames)
    # Files can hold more point channels than labels, or the reverse.
    count = min(len(labels), points.shape[1])
    return labels[:count], points[:, :count], rate, metadata


def unit_scale(units):
    """Metres per file unit."""
    try:
        return METRES_PER_UNIT[units.strip().lower()]
    except KeyError:
        raise ValueError(
            f"Unknown length unit {units!r} in the C3D file; set it with --units"
        ) from None


def project_to_floor(points, up):
    """Drop the vertical axis, giving a right-handed view from above."""
    x, y, z = np.moveaxis(points, -1, 0)
    if up == "z":
        return np.stack([x, y], axis=-1)
    if up == "y":
        # With Y up, +Z points towards the viewer, so negate it. Without this
        # the floor plan comes out mirrored.
        return np.stack([x, -z], axis=-1)
    if up == "x":
        return np.stack([y, z], axis=-1)
    raise ValueError(f"up must be 'x', 'y' or 'z', not {up!r}")


def group_by_subject(labels):
    """Map subject -> {marker name: column}, using 'Subject:Marker' labels."""
    subjects = {}
    for column, label in enumerate(labels):
        subject, separator, marker = label.rpartition(":")
        if not marker or marker.startswith("*"):  # unidentified trajectory
            continue
        name = subject if separator else "subject"
        subjects.setdefault(name, {})[marker] = column
    if not subjects:
        raise ValueError("The C3D file has no labelled markers")
    return subjects


def choose_root_markers(markers, requested=None):
    """Pick the marker names whose average stands for the body's position."""
    by_upper = {name.upper(): name for name in markers}
    if requested:
        missing = [name for name in requested if name.upper() not in by_upper]
        if missing:
            raise ValueError(
                f"Markers not found: {', '.join(missing)}. "
                f"Available: {', '.join(sorted(markers))}"
            )
        return [by_upper[name.upper()] for name in requested]
    for candidates in ROOT_MARKER_SETS:
        found = [by_upper[name] for name in candidates if name in by_upper]
        if found:
            return found
    return list(markers)  # no pelvis: fall back to the centre of all markers


def fill_short_gaps(xy, max_gap):
    """Linearly interpolate interior NaN runs of at most max_gap frames."""
    xy = xy.copy()
    missing = np.isnan(xy).any(axis=1)
    edges = np.flatnonzero(np.diff(np.r_[False, missing, False].astype(int)))
    for start, stop in zip(edges[::2], edges[1::2]):
        if start == 0 or stop == len(xy) or stop - start > max_gap:
            continue
        for axis in range(xy.shape[1]):
            xy[start:stop, axis] = np.interp(
                np.arange(start, stop),
                [start - 1, stop],
                [xy[start - 1, axis], xy[stop, axis]],
            )
    return xy


def extract_root_positions(path, markers=None, up=None, units=None, max_gap_s=0.5):
    """Return a DataFrame of floor positions. See the module docstring.

    The up axis and units come from the file unless given. Tracking gaps of up
    to max_gap_s seconds are interpolated; longer ones stay NaN.
    """
    labels, points, rate, metadata = read_markers(path)
    scale = unit_scale(units or metadata["units"])
    if up is None:
        # Y_SCREEN names the axis drawn upwards on screen, e.g. '+Z'.
        axis = metadata["y_screen"][-1:].lower()
        up = axis if axis in ("x", "y", "z") else "z"
    floor = project_to_floor(points, up) * scale

    tables, root_markers = [], {}
    for subject, columns in group_by_subject(labels).items():
        chosen = choose_root_markers(columns, markers)
        root_markers[subject] = chosen
        tracks = floor[:, [columns[name] for name in chosen]]
        seen = ~np.isnan(tracks).any(axis=2)
        count = seen.sum(axis=1)
        total = np.where(seen[..., None], tracks, 0.0).sum(axis=1)
        xy = np.full((len(floor), 2), np.nan)
        np.divide(total, count[:, None], out=xy, where=count[:, None] > 0)
        xy = fill_short_gaps(xy, int(round(max_gap_s * rate)))
        frame = np.arange(len(xy))
        tables.append(pd.DataFrame({
            "subject": subject, "frame": frame, "time_s": frame / rate,
            "x_m": xy[:, 0], "y_m": xy[:, 1],
        }))
    positions = pd.concat(tables, ignore_index=True)
    positions.attrs = {"rate_hz": rate, "up": up, "root_markers": root_markers}
    return positions


def add_c3d_arguments(parser):
    group = parser.add_argument_group("C3D options")
    group.add_argument("--markers", nargs="+", metavar="NAME",
                       help="markers to average as the root (default: detect pelvis markers)")
    group.add_argument("--up", choices=["x", "y", "z"],
                       help="vertical axis (default: from the file, else z)")
    group.add_argument("--units", help="length unit, e.g. mm or m (default: from the file)")
    group.add_argument("--max-gap", type=float, default=0.5, metavar="SECONDS",
                       help="longest tracking gap to interpolate (default: %(default)s)")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Extract floor positions from a C3D motion-capture file.")
    parser.add_argument("input", type=Path, help="C3D file")
    parser.add_argument("-o", "--output", type=Path, default=Path("positions.csv"))
    add_c3d_arguments(parser)
    args = parser.parse_args(argv)
    try:
        positions = extract_root_positions(
            args.input, args.markers, args.up, args.units, args.max_gap)
    except (OSError, ValueError) as error:
        sys.exit(f"error: {error}")
    positions.to_csv(args.output, index=False, float_format="%.4f")
    info = positions.attrs
    print(f"Frame rate {info['rate_hz']:g} Hz, vertical axis {info['up']}")
    for subject, table in positions.groupby("subject"):
        print(f"  {subject}: root = {', '.join(info['root_markers'][subject])}; "
              f"tracked {table['x_m'].notna().mean():.1%} of {len(table)} frames")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
