import c3d
import numpy as np
import pandas as pd
import pytest

import extract_root_positions as extract
import generate_heatmap as heatmap
from make_sample_data import make_sample


def write_c3d(path, labels, points, units="mm", y_screen="+Z", rate=10.0):
    """points: (frames, markers, 3); NaN marks an untracked sample."""
    writer = c3d.Writer(point_rate=rate, point_units=units)
    writer.set_point_labels(labels)
    writer.set_screen_axis("+X", y_screen)
    points = np.asarray(points, float)
    data = np.zeros((*points.shape[:2], 5), np.float32)
    data[..., :3] = np.nan_to_num(points)
    data[..., 3] = np.where(np.isnan(points).any(axis=2), -1, 0)
    writer.add_frames([(frame, np.zeros((0, 1), np.float32)) for frame in data])
    with open(path, "wb") as handle:
        writer.write(handle)
    return path


def track(xy, subject="a", rate=10.0):
    xy = np.asarray(xy, float)
    return pd.DataFrame({"subject": subject, "time_s": np.arange(len(xy)) / rate,
                         "x_m": xy[:, 0], "y_m": xy[:, 1]})


def test_pelvis_is_averaged_and_converted_to_metres(tmp_path):
    frame = [[1000, 2000, 900], [3000, 4000, 900], [9000, 9000, 1700]]
    path = write_c3d(tmp_path / "a.c3d", ["W1:LASI", "W1:RASI", "W1:HEAD"], [frame] * 3)
    table = extract.extract_root_positions(path)
    assert set(table["subject"]) == {"W1"}
    np.testing.assert_allclose(table[["x_m", "y_m"]], [[2, 3]] * 3, atol=1e-5)
    np.testing.assert_allclose(table["time_s"], [0, 0.1, 0.2])


def test_subjects_are_kept_apart(tmp_path):
    path = write_c3d(tmp_path / "a.c3d", ["A:HIPS", "B:HIPS"],
                     [[[1, 1, 0], [5, 5, 0]]] * 2, units="m")
    means = extract.extract_root_positions(path).groupby("subject")["x_m"].mean()
    assert means.to_dict() == {"A": 1, "B": 5}


def test_y_up_file_gives_unmirrored_floor(tmp_path):
    path = write_c3d(tmp_path / "a.c3d", ["HIPS"], [[[1, 0.9, 2]]] * 2,
                     units="m", y_screen="+Y")
    table = extract.extract_root_positions(path)
    np.testing.assert_allclose(table[["x_m", "y_m"]], [[1, -2]] * 2)


def test_missing_and_unknown_inputs_are_reported(tmp_path):
    path = write_c3d(tmp_path / "a.c3d", ["HIPS"], [[[1, 1, 1]]] * 2, units="xx")
    with pytest.raises(ValueError, match="unit"):
        extract.extract_root_positions(path)
    with pytest.raises(ValueError, match="Available: HIPS"):
        extract.extract_root_positions(path, units="mm", markers=["TOE"])


def test_only_short_gaps_are_filled(tmp_path):
    x = np.arange(20.0)
    x[3:5] = np.nan
    x[8:16] = np.nan
    points = np.stack([x, x, x], axis=1)[:, None]
    path = write_c3d(tmp_path / "a.c3d", ["HIPS"], points, units="m")
    result = extract.extract_root_positions(path, max_gap_s=0.5)["x_m"]
    np.testing.assert_allclose(result[:8], np.arange(8))
    assert result[8:16].isna().all()


def test_occupancy_is_time_and_blur_conserves_it():
    positions = pd.concat([track([[0.25, 0.25]] * 100), track([[1.25, 0.75]] * 50, "b")])
    occupancy = heatmap.compute_occupancy(positions, bounds=(0, 2, 0, 1))
    assert occupancy.raw.shape == (4, 2)
    assert occupancy.raw[0, 0] == pytest.approx(10)
    assert occupancy.raw[2, 1] == pytest.approx(5)
    assert occupancy.smooth.sum() == pytest.approx(15)
    assert occupancy.utilization == pytest.approx(2 / 8)


def test_time_outside_bounds_is_counted():
    occupancy = heatmap.compute_occupancy(track([[0.5, 0.5]] * 10 + [[9, 9]] * 10),
                                          bounds=(0, 1, 0, 1))
    assert occupancy.outside_s == pytest.approx(1.0)


def test_default_bounds_contain_everything():
    occupancy = heatmap.compute_occupancy(track([[0, 0], [1, 1], [-0.7, 2]]))
    assert occupancy.outside_s == 0


def test_hotspots_are_ranked_by_dwell():
    walk = np.column_stack([np.linspace(0.1, 19.9, 400), np.full(400, 5.0)])
    positions = track(np.concatenate([[[2, 2]] * 500, walk, [[15, 8]] * 1000]))
    spots = heatmap.find_hotspots(heatmap.compute_occupancy(positions, bounds=(0, 20, 0, 10)))
    np.testing.assert_allclose(spots.loc[[1, 2], ["x_m", "y_m"]], [[15, 8], [2, 2]], atol=0.6)


def test_travel_ignores_standing():
    walk = np.column_stack([np.linspace(0, 10, 101), np.zeros(101)])  # 1 m/s for 10 s
    travel = heatmap.summarize_travel(track(np.concatenate([walk, [[10, 0]] * 100])))
    assert travel.loc["a", "distance_m"] == pytest.approx(10)
    assert travel.loc["a", "walking_share"] == pytest.approx(0.5)


def test_command_line_end_to_end(tmp_path):
    source, csv = tmp_path / "s.c3d", tmp_path / "p.csv"
    make_sample(source, workers=2, minutes=1)
    extract.main([str(source), "-o", str(csv)])
    for data in (source, csv):
        out = tmp_path / f"{data.stem}.png"
        heatmap.main([str(data), "-o", str(out), "--bounds", "0", "30", "0", "20"])
        assert out.stat().st_size > 10_000
