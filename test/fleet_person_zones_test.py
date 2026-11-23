"""Per-person proxemic zone metrics (fleet.py) and the report's table_metrics option (2026-11-11)."""
import numpy as np
import pandas as pd
import pytest

from social_evaluation.benchmark_report.config import format_metric_groups, table_metric_keys
from social_evaluation.metrics_evaluation import metrics_dict

from fleet_metrics_test import _agent_df, _robot_df

ZONES = ("intimate", "personal", "social", "public")
RADII = {"robot_radius": 0.0, "agent_radius": 0.0}   # body gap = centre distance


def _zones(agents, robots):
    return {z: metrics_dict[f"fleet_person_{z}_space_intrusions"](agents, None, df_robots=robots, **RADII)[0]
            for z in ZONES}


def test_closest_robot_sets_the_zone_and_shares_add_up():
    # Person 0 at the origin; robot a at 0.3 m (intimate) for the first half then at 2 m (social),
    # robot b always at 5 m. Person 1 far away: public all the time.
    t = np.arange(0.0, 10.0, 0.5)
    first = t < 5.0
    robots = {"a": _robot_df(np.where(first, 0.3, 2.0), np.zeros_like(t), t),
              "b": _robot_df(np.full_like(t, 5.0), np.zeros_like(t), t)}
    agents = [_agent_df(np.zeros_like(t), np.zeros_like(t), times=t),
              _agent_df(np.full_like(t, 100.0), np.zeros_like(t), times=t)]
    z = _zones(agents, robots)
    assert sum(z.values()) == pytest.approx(100.0)
    # person 1 is public all the time (50 of the 100 after averaging the 2 people); person 0 never is
    assert z["public"] == pytest.approx(50.0)
    assert z["intimate"] + z["social"] == pytest.approx(50.0)       # person 0: split by robot a only
    assert z["intimate"] > 0 and z["social"] > 0 and z["personal"] == pytest.approx(0.0)
    ip = metrics_dict["fleet_person_intimate_personal_space_intrusions"](
        agents, None, df_robots=robots, **RADII)[0]
    assert z["intimate"] + z["personal"] == pytest.approx(ip)


def test_zone_metrics_need_fleet_data():
    assert np.isnan(metrics_dict["fleet_person_social_space_intrusions"]([], None, df_robots=None)[0])


def test_table_metrics_selects_and_orders_table_columns():
    spec = {"total": {
        "a": {"name": "A", "direction": "UP"}, "b": {"name": "B", "direction": "DOWN"},
        "c": {"name": "C", "direction": "DOWN"},
        "table_metrics": ["c", "a", "missing"], "plot_metrics": ["b"]}}
    formatted, _, _, _, plot_keys = format_metric_groups(spec)
    assert list(formatted["total"]) == ["a", "b", "c"]          # table_metrics is not a metric
    assert plot_keys == {"total": ["b"]}
    assert table_metric_keys(spec) == {"total": ["c", "a"]}
    assert table_metric_keys({"g": {"a": {"name": "A"}}}) == {}
