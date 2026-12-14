import numpy as np
import pandas as pd

from social_evaluation.benchmark_report.timeseries import series_matrix
from social_evaluation.metrics_evaluation.series import data_series, run_series


def _robot(xs, y=0.0):
    t = np.arange(len(xs), dtype=float)
    return pd.DataFrame({"time": t, "position_x": np.asarray(xs, float), "position_y": np.full(len(xs), y),
                         "yaw": np.zeros(len(xs))})


def _agent(xs, y):
    n = len(xs)
    return pd.DataFrame({"time": np.arange(n, dtype=float), "position_x": np.asarray(xs, float),
                         "position_y": np.full(n, y), "yaw": np.zeros(n), "velocity_x": np.zeros(n),
                         "velocity_y": np.zeros(n), "angular_velocity_z": np.zeros(n), "behavior": ["1"] * n,
                         "group_id": ["-1"] * n, "id": ["1"] * n})


def _run():
    return {"robots": {"r1": _robot([0, 1, 2, 3], 1.0), "r2": _robot([0, 1, 2, 3], -1.0)},
            "agents": [_agent([3, 3, 3, 3], 5.0)], "goal": (0.0, 0.0),
            "result": pd.DataFrame({"data": ["Success"]})}


def test_run_series_on_grid():
    s = run_series(_run(), {"agent_radius": 0.3, "robot_radius": 0.2}, dt=0.5)
    np.testing.assert_allclose(s["t"], np.arange(0, 3.01, 0.5))
    np.testing.assert_allclose(s["drift"], s["t"], atol=1e-6)          # centroid moves along x from the goal
    np.testing.assert_allclose(s["spread"], 1.0, atol=1e-6)            # robots 2 m apart
    # closest robot (y = 1) to the pedestrian (3, 5): body gap at t = 3 is 4 - 0.2 - 0.3
    assert abs(s["gap"][-1] - 3.5) < 1e-6
    assert s["memory"] is None and s["u_social"] is None


def test_run_series_hold_point_and_missing_people():
    s = run_series(_run(), {"hold_point": [3.0, 0.0]}, dt=1.0)
    np.testing.assert_allclose(s["drift"], [3, 2, 1, 0], atol=1e-6)
    assert run_series({**_run(), "agents": []}) is None


def test_data_series_tags_run_and_result():
    out = data_series({"/b/env/ep/nav/experiment_7/experiment_7_0.db3": _run()})
    assert out[0]["run"] == 7 and out[0]["result"] == "Success"


def test_series_matrix_half_runs_rule():
    runs = [{"t": np.arange(0, 3.01, 1.0), "x": np.ones(4)},
            {"t": np.arange(0, 1.01, 1.0), "x": np.full(2, 3.0)},
            {"t": np.arange(0, 1.01, 1.0), "x": np.full(2, 5.0)},
            {"t": np.arange(0, 1.01, 1.0), "x": None}]
    grid, Y = series_matrix(runs, "x", dt=1.0)
    np.testing.assert_allclose(grid, [0, 1, 2, 3])
    assert Y.shape == (3, 4)                           # the run without x is left out
    assert np.isfinite(Y[:, :2]).all()                 # 3 of 3 running
    assert np.isnan(Y[:, 2:]).all()                    # 1 of 3 running: dropped
    assert series_matrix(runs, "missing") == (None, None)
