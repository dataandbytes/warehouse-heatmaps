"""Write a SYNTHETIC C3D recording, so the project runs without real data.

Four simulated workers carry goods between a dock, storage aisles and a packing
station in a 30 m x 20 m warehouse. This is made-up movement, not a measurement.

    python src/make_sample_data.py
"""

import argparse
from pathlib import Path

import c3d
import numpy as np

RATE = 10.0  # Hz
SPEED = 1.3  # m/s, a normal walking pace
AISLES = [6.0, 10.0, 14.0, 18.0, 22.0]  # x of each aisle; racking lies between them
AISLE_WEIGHTS = [0.35, 0.25, 0.2, 0.12, 0.08]
CROSS_AISLES = [3.0, 17.0]  # y of the walkways joining the aisles
PACKING = (26.5, 3.0)
DOCK = (2.5, 17.0)
PELVIS = {  # metres from the pelvis centre
    "LASI": (0.10, 0.12), "RASI": (0.10, -0.12),
    "LPSI": (-0.10, 0.05), "RPSI": (-0.10, -0.05),
}


def _route(start, goal):
    """Corner points of a walk that stays in the aisles."""
    if start[0] == goal[0]:
        return [goal]
    cross = min(CROSS_AISLES, key=lambda y: abs(start[1] - y) + abs(goal[1] - y))
    return [(start[0], cross), (goal[0], cross), goal]


def simulate_worker(rng, frames):
    """Return (frames, 2) pelvis positions in metres."""
    here = DOCK if rng.random() < 0.5 else PACKING
    path = [np.array([here])]
    length = 1
    while length < frames:
        aisle = rng.choice(AISLES, p=AISLE_WEIGHTS)
        pick = (aisle, rng.uniform(5, 15))
        drop = PACKING if rng.random() < 0.75 else DOCK
        for stop, wait in ((pick, rng.uniform(4, 12)), (drop, rng.uniform(10, 25))):
            for corner in _route(here, stop):
                steps = int(np.ceil(np.hypot(corner[0] - here[0], corner[1] - here[1])
                                    / SPEED * RATE))
                if steps:
                    path.append(np.linspace(here, corner, steps + 1)[1:])
                here = corner
            path.append(np.tile(here, (int(wait * RATE), 1)))
        length = sum(map(len, path))
    # Slow drift around the ideal line, as people do not walk on rails.
    noise = rng.normal(size=(frames + 40, 2))
    kernel = np.hanning(41)
    drift = np.stack([np.convolve(noise[:, k], kernel / np.linalg.norm(kernel), "valid")
                      for k in range(2)], axis=1)
    return np.concatenate(path)[:frames] + 0.25 * drift


def make_sample(path, workers=4, minutes=8.0, seed=7):
    rng = np.random.default_rng(seed)
    frames = int(minutes * 60 * RATE)
    labels, markers = [], []
    for number in range(1, workers + 1):
        pelvis = simulate_worker(rng, frames)
        for name, offset in PELVIS.items():
            xyz = np.column_stack([pelvis + offset, rng.normal(0.95, 0.01, frames)]) * 1000
            seen = np.ones(frames, bool)
            for start in rng.integers(0, frames, 12):  # brief occlusions
                seen[start:start + rng.integers(2, 15)] = False
            xyz[~seen] = 0
            residual = np.where(seen, 0, -1)
            labels.append(f"Worker{number}:{name}")
            markers.append(np.column_stack([xyz, residual, np.zeros(frames)]))
    points = np.stack(markers, axis=1).astype(np.float32)

    writer = c3d.Writer(point_rate=RATE, point_units="mm")
    writer.set_point_labels(labels)
    writer.set_screen_axis("+X", "+Z")
    no_analog = np.zeros((0, 1), np.float32)
    writer.add_frames([(frame, no_analog) for frame in points])
    with open(path, "wb") as handle:
        writer.write(handle)


def main():
    parser = argparse.ArgumentParser(description="Write a synthetic sample C3D file.")
    parser.add_argument("-o", "--output", type=Path, default=Path("data/sample_warehouse.c3d"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--minutes", type=float, default=8.0)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    make_sample(args.output, args.workers, args.minutes, args.seed)
    print(f"Wrote {args.output} (synthetic data)")


if __name__ == "__main__":
    main()
