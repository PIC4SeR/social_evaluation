"""Fleet time series of a run on a common time grid, for plotting across runs.

Every series comes from the fleet metric library, with the same metrics config as the
metrics (radii, control-point offset, hold point, social-potential parameters), on a
``dt`` grid from the run's first robot sample:

  drift      distance of the fleet's (control-point) centroid from the set point: the
             config's ``hold_point``, else the run's goal, else the first centroid sample
             (``centroid_drift_series``; its max is ``centroid_max_drift``)
  spread     RMS distance of the robots from their centroid (``formation_spread_series``)
  gap        smallest robot-person body gap of the fleet (``robot_person_gaps``; its min
             is ``fleet_min_distance_to_people``)
  potential  asymmetric Gaussian social potential summed over robot-person pairs
             (``social_potential_series``)
  u_social   fleet mean of |u_social| (``run_data["u_social"]``, swarm_control only)
  u_common   fleet mean of |u_c| (``run_data["u_common"]``)
  u_total    fleet mean of the commanded |u| (``run_data["command"]``)
  memory     fleet mean of the social memory |z| (``social_memory_series``)

A series the run has no data for is None. ``metrics_evaluation --series-output-dir``
writes them, one pickle per input (a list of per-run dicts, plus ``t``, ``run`` and
``result``); ``benchmark_report``'s ``plot_timeseries`` draws them.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Mapping, Optional

import numpy as np

from social_evaluation.metrics_evaluation.fleet import (
    centroid_drift_series,
    formation_spread_series,
    robot_person_gaps,
    social_memory_series,
    social_potential_series,
)

DT = 0.1
QUANTITIES = ("drift", "spread", "gap", "potential", "u_social", "u_common", "u_total", "memory")


def on_grid(grid: np.ndarray, times: Any, values: Any) -> Optional[np.ndarray]:
    """``values`` linearly interpolated on ``grid`` (NaN outside their time span); None with < 2 finite samples."""
    times = np.asarray(times, dtype=float)
    values = np.asarray(values, dtype=float)
    ok = np.isfinite(values)
    if ok.sum() < 2:
        return None
    return np.interp(grid, times[ok], values[ok], left=np.nan, right=np.nan).astype(np.float32)


def fleet_norm(grid: np.ndarray, vectors: Optional[Mapping[str, Any]]) -> Optional[np.ndarray]:
    """Mean over the robots of |(x, y)| of a per-robot vector topic, on the grid (None if absent)."""
    rows = [on_grid(grid, df["time"], np.hypot(df["x"], df["y"]))
            for df in (vectors or {}).values() if len(df)]
    rows = [r for r in rows if r is not None]
    if not rows:
        return None
    with np.errstate(all="ignore"):
        return np.nanmean(np.vstack(rows), axis=0).astype(np.float32)


def run_series(run: Mapping[str, Any], config: Optional[Mapping[str, Any]] = None, dt: float = DT,
               goal: Any = None) -> Optional[Dict[str, Any]]:
    """The run's fleet series on a ``dt`` grid ({quantity: array or None, "t": time since the first robot
    sample}); None for a run without robots or pedestrians. ``config``: the metrics_config; ``goal`` overrides
    the run's goal as the drift reference (the config's ``hold_point`` still comes first)."""
    config = dict(config or {})
    robots = {k: v for k, v in (run.get("robots") or {}).items() if len(v)}
    agents = run.get("agents") or []
    if not robots or not agents:
        return None
    t0 = min(float(v["time"].iloc[0]) for v in robots.values())
    t1 = max(float(v["time"].iloc[-1]) for v in robots.values())
    grid = np.arange(t0, t1 + 1e-9, dt)
    reference = config.get("hold_point")
    if reference is None:
        reference = goal if goal is not None else run.get("goal")
    out: Dict[str, Any] = {}
    drift = centroid_drift_series(robots, reference, float(config.get("control_point_offset", 0.0)))
    out["drift"] = on_grid(grid, drift["time"], drift["drift"]) if len(drift) else None
    spread = formation_spread_series(robots)
    out["spread"] = on_grid(grid, spread["time"], spread["spread"]) if len(spread) else None
    gaps = robot_person_gaps(agents, robots, **config)
    out["gap"] = (on_grid(grid, gaps["time"], gaps.drop(columns="time").min(axis=1, skipna=True))
                  if len(gaps) else None)
    potential = social_potential_series(robots, agents, **config)
    out["potential"] = on_grid(grid, potential["time"], potential["potential"]) if len(potential) else None
    out["u_social"] = fleet_norm(grid, run.get("u_social"))
    out["u_common"] = fleet_norm(grid, run.get("u_common"))
    out["u_total"] = fleet_norm(grid, run.get("command"))
    memory = social_memory_series(run.get("memory") or {})
    out["memory"] = on_grid(grid, memory["time"], memory["z_norm"]) if len(memory) else None
    out["t"] = (grid - t0).astype(np.float32)
    return out


def _result(run: Mapping[str, Any]) -> str:
    result = run.get("result")
    try:
        return str(result.iloc[0, 0])
    except Exception:  # noqa: BLE001  (no result recorded)
        return "unknown"


def data_series(data: Mapping[str, Any], config: Optional[Mapping[str, Any]] = None, dt: float = DT,
                goal: Any = None) -> List[Dict[str, Any]]:
    """The series of every run of one extraction pickle (``{bag key: run}``), each with ``run`` (the
    ``experiment_<N>`` of its bag key, as the metrics' ``run`` column) and ``result``."""
    out = []
    for key, run in data.items():
        series = run_series(run, config, dt, goal)
        if series is None:
            continue
        found = re.findall(r"experiment_(\d+)", str(key))
        series.update(run=int(found[-1]) if found else None, result=_result(run))
        out.append(series)
    return out
