"""Time-series figures of a benchmark report: median and IQR band over runs, per navigator.

Reads per-run series (``metrics_evaluation --series-output-dir``, see
:mod:`social_evaluation.metrics_evaluation.series`) laid out as the metrics,
``<series_root>/<navigator>/<env>/<episode>.pickle``. One figure per quantity, one panel
per episode group (per displayed episode without groups); each navigator's median over
its runs (line) and inter-quartile range (band), against the time since the run started,
drawn while at least half of the runs are still running. Each figure is written as
``plots/timeseries_NN_<quantity>.png`` with a ``.txt`` caption (LaTeX) that the LaTeX
driver puts under it.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np

from social_evaluation.metrics_evaluation.series import DT, QUANTITIES

# quantity: (y label, caption). Captions are LaTeX (the report driver includes them as they are).
LABELS: Dict[str, Tuple[str, str]] = {
    "drift": ("centroid drift (m)",
              r"Centroid drift: distance of the fleet's control-point centroid from the set point (m)."),
    "spread": ("formation spread (m)",
               r"Formation spread $s(t)$: RMS distance of the robots from their centroid (m)."),
    "gap": ("min gap to people (m)",
            r"Smallest robot--person body gap of the fleet (m). Dashed: 1.2~m (personal zone), dotted: 0.45~m "
            r"(intimate zone)."),
    "potential": ("social potential",
                  r"Social potential: the asymmetric Gaussian potential of swarm\_control summed over "
                  r"robot--person pairs (the same Gaussian form for every navigator)."),
    "u_social": (r"$|u_{social}|$ (m/s)",
                 r"Social input $|u_{social}|$ of the control law (saturated cost anti-gradient plus safety "
                 r"barrier), mean over the robots (m/s)."),
    "u_common": (r"$|u_c|$ (m/s)", r"Common input $|u_c|$ of the centroid law, mean over the robots (m/s)."),
    "u_total": (r"$|u|$ (m/s)",
                r"Commanded velocity $|u|$ (formation, common input, social input and memory feedback), mean over "
                r"the robots (m/s)."),
    "memory": (r"$|z|$ (m)",
               r"Social memory $|z|$, mean over the robots (m). Only navigators with the memory term record it."),
}
# quantity: [(y, line style)] reference lines; gap: the personal and intimate zone limits
HLINES: Dict[str, List[Tuple[float, str]]] = {"gap": [(1.2, "--"), (0.45, ":")]}
FONT_SIZES = {"title": 12, "axis_label": 11, "tick_label": 10, "legend": 10}
METHOD = (r" Median over runs (line) and interquartile range (band) per navigator, against time since the run "
          r"started; drawn while at least half of the runs are still running.")


def load_series(root: Path, navigator: str, episode: str) -> List[Dict[str, Any]]:
    """The runs of ``<root>/<navigator>/<env>/<episode>.pickle`` (``episode`` = ``<env>/<episode>``); [] if absent."""
    path = Path(root) / navigator / f"{episode}.pickle"
    return pickle.loads(path.read_bytes()) if path.exists() else []


def series_matrix(runs: Sequence[Mapping[str, Any]], key: str,
                  dt: float = DT) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """(grid, runs x grid matrix) of quantity ``key``, on a ``dt`` grid from 0 to the longest run; NaN after a
    run's end, and in every column where fewer than half of the runs are still running. (None, None) without
    data."""
    runs = [r for r in runs if r.get(key) is not None]
    if not runs:
        return None, None
    t_max = max(float(r["t"][-1]) for r in runs)
    grid = np.arange(0.0, t_max + 1e-9, dt)
    Y = np.vstack([np.interp(grid, r["t"], r[key], right=np.nan) for r in runs]).astype(float)
    Y[:, np.isfinite(Y).sum(axis=0) < len(runs) / 2] = np.nan   # half the runs still going
    return grid, Y


def median_iqr(ax: Any, grid: np.ndarray, Y: np.ndarray, color: Any, label: Optional[str] = None,
               lw: float = 2.0, alpha: float = 0.25) -> None:
    """Median over the rows of ``Y`` (line) and their inter-quartile range (band)."""
    with np.errstate(all="ignore"):
        ax.fill_between(grid, np.nanpercentile(Y, 25, axis=0), np.nanpercentile(Y, 75, axis=0),
                        color=color, alpha=alpha, lw=0)
        ax.plot(grid, np.nanmedian(Y, axis=0), color=color, lw=lw, label=label)


class TimeseriesMixin:
    """``plot_timeseries`` for :class:`BenchmarkReport`."""

    def _timeseries_groups(self) -> Dict[str, List[str]]:
        """{panel title: episode keys}: the episode groups, else the displayed episodes."""
        key_of = {name: key for key, name in self.config.episode_names.items()}
        if self.config.episode_groups:
            return {g: [key_of.get(m, m) for m in members] for g, members in self.config.episode_groups.items()}
        return {name: [key_of.get(name, name)] for name in self.ordered_experiments}

    def plot_timeseries(
        self,
        series_root: Path,
        quantities: Optional[Sequence[str]] = None,
        xmax: Optional[float] = None,
        note: str = "",
        ylabels: Optional[Mapping[str, str]] = None,
        captions: Optional[Mapping[str, str]] = None,
        hlines: Optional[Mapping[str, Sequence[Sequence[Any]]]] = None,
        font_sizes: Optional[Mapping[str, int]] = None,
        dt: float = DT,
    ) -> List[Path]:
        """One ``plots/timeseries_NN_<quantity>.png`` (+ ``.txt`` caption) per quantity with data, in the order
        of ``quantities`` (default: every quantity of the series module); quantities no run recorded (e.g. the
        controller topics of a bag without them) are skipped. ``xmax`` cuts the time axis, ``note`` is appended
        to every caption, ``ylabels`` / ``captions`` / ``hlines`` ({quantity: [[y, linestyle], ...]}) override
        the defaults per quantity."""
        fs = {**FONT_SIZES, **(font_sizes or {})}
        hl = {**HLINES, **{k: [tuple(v) for v in vs] for k, vs in (hlines or {}).items()}}
        groups = self._timeseries_groups()
        navs = list(self.config.navigators)
        names = self.config.navigator_names
        data = {(g, nav): [r for ep in eps for r in load_series(series_root, nav, ep)]
                for g, eps in groups.items() for nav in navs}
        if not any(data.values()):
            return []
        out_dir = self.output_dir_figures()
        out_dir.mkdir(parents=True, exist_ok=True)
        written: List[Path] = []
        number = 0
        for key in quantities or QUANTITIES:
            if not any(r.get(key) is not None for runs in data.values() for r in runs):
                continue
            number += 1
            ylabel, caption = LABELS.get(key, (key, key.replace("_", r"\_") + "."))
            ylabel = (ylabels or {}).get(key, ylabel)
            caption = (captions or {}).get(key, caption)
            ncols = len(groups)
            with plt.rc_context({"font.size": fs["tick_label"], "font.weight": "normal",
                                 "axes.labelweight": "normal", "axes.titleweight": "normal"}):
                fig, axes = plt.subplots(1, ncols, figsize=(max(5.2 * ncols, 7.0), 3.6), squeeze=False,
                                         sharey=True)
                for c, group in enumerate(groups):
                    ax = axes[0, c]
                    for nav in navs:
                        grid, Y = series_matrix(data[(group, nav)], key, dt)
                        if grid is None:
                            continue
                        label = names.get(nav, nav)
                        median_iqr(ax, grid, Y, self.navigator_palette.get(label, "black"), label)
                    for y, ls in hl.get(key, []):
                        ax.axhline(float(y), color="#52514e", lw=1.0, ls=ls)
                    if xmax is not None:
                        ax.set_xlim(0.0, xmax)
                    ax.set_title(group, fontsize=fs["title"])
                    ax.set_xlabel("time since start (s)", fontsize=fs["axis_label"])
                    ax.tick_params(labelsize=fs["tick_label"])
                    ax.grid(color="#e1e0d9", lw=0.6)
                axes[0, 0].set_ylabel(ylabel, fontsize=fs["axis_label"])
                handles, labels = axes[0, 0].get_legend_handles_labels()
                seen = dict(zip(labels, handles))
                fig.legend(list(seen.values()), list(seen.keys()), loc="lower center",
                           ncol=min(len(seen), 6 if ncols > 1 else 3), frameon=False, fontsize=fs["legend"])
                fig.tight_layout(rect=(0, 0.13 if (ncols > 1 or len(seen) <= 3) else 0.22, 1, 1))
                stem = out_dir / f"timeseries_{number:02d}_{key}"
                fig.savefig(stem.with_suffix(".png"), dpi=150)
                plt.close(fig)
            cut = rf" The time axis stops at {xmax:g}~s." if xmax is not None else ""
            stem.with_suffix(".txt").write_text(caption + METHOD + cut + (" " + note if note else "") + "\n")
            written.append(stem.with_suffix(".png"))
        return written
