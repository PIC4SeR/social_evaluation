#!/usr/bin/env python3
# PYTHON_ARGCOMPLETE_OK
"""Animations of the most representative runs, side by side.

Representative run. Every run is a point in the space of a few metrics, each
metric divided by its inter-quartile range over the runs being compared (the
standard deviation where the IQR is 0). A navigator's representative run is the
one closest to the navigator's median point; a metric a run has no value for
adds nothing to its distance.

Two ways to fill a video with panels:

``joint``        one panel per navigator, all from the same episode, so the
                 navigators face the same initial conditions: the episode
                 where the summed distance of the navigators' closest runs is
                 smallest.
``per_outcome``  one panel per (navigator, outcome), each the run closest to
                 the median of that navigator's runs with that outcome (IQR and
                 median over those runs only), whatever its episode: e.g. one
                 example of every kind of failure.

``outcome`` restricts the runs first: ``all``, ``success``, ``failure``, or
``modal`` (each navigator's most frequent result); ``exclude_modal`` drops each
navigator's most frequent result (with ``failure``: only the failures that are
not the typical outcome).

Each run is plotted with ``plot_trajectories``' own single-run plot
(``plot_experiment_single`` + ``save_animation_outputs``), the whole room in
view, into ``<output>/<video>/<k>_<panel>.mp4`` plus the last frame as
``.png``; ffmpeg then puts the panels side by side in ``<output>/<video>.mp4``,
with the navigator above each panel and, once its run has ended, the outcome
and the configured metrics. ``<output>/selection.json`` lists every chosen run.

Data: the metric pickles of ``metrics_evaluation --base-path E
--base-output-dir M`` (``M/<rel>.pickle`` holds the metrics of the runs in
``E/<rel>.pickle``; a row's ``run`` is the ``experiment_<run>`` of its bag key).

    representative_runs --config-file config/representative_runs.yaml --output-dir videos
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import pickle
import re
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import argcomplete
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from matplotlib import font_manager  # noqa: E402

import social_evaluation.trajectory_plots as pu  # noqa: E402
from social_evaluation.metrics_evaluation_ import _run_id  # noqa: E402
from social_evaluation.plot_trajectories_ import (  # noqa: E402
    plot_experiment_single,
    save_animation_outputs,
)

OUTCOME_LABELS = {
    "Success": "success",
    "Failure: Timeout": "timeout",
    "Failure: Collision with environment": "wall collision",
    "Failure: Collision with agent": "pedestrian collision",
    "Failure: Collision with robot": "robot collision",
}
FAIL_COLOR = "0xb8141a"
ROOM_MARGIN = 0.15  # m around the walls when the axis limits come from the obstacles


# ----------------------------------------------------------------------------------------------- selection
def metric_distances(runs: pd.DataFrame, columns: Sequence[str], by: str) -> pd.Series:
    """Distance of every run from the median point of its ``by`` group in the space of ``columns``, each column
    divided by its IQR over all of ``runs`` (its standard deviation where the IQR is 0). NaN values add nothing."""
    X = runs[list(columns)].astype(float)
    scale = (X.quantile(0.75) - X.quantile(0.25)).replace(0, np.nan).fillna(X.std())
    med = X.groupby(runs[by]).transform("median")
    return np.sqrt((((X - med) / scale) ** 2).sum(axis=1))


def modal_results(runs: pd.DataFrame, nav_col: str = "algorithm", result_col: str = "result") -> pd.Series:
    """Each navigator's most frequent result."""
    return runs.groupby(nav_col)[result_col].agg(lambda s: s.value_counts().index[0])


def filter_outcome(runs: pd.DataFrame, outcome: Any = "all", exclude_modal: bool = False,
                   nav_col: str = "algorithm", result_col: str = "result") -> pd.DataFrame:
    """The runs whose result matches ``outcome`` (all | success | failure | modal | a list of result strings),
    without each navigator's most frequent result if ``exclude_modal``; modal results over all of ``runs``."""
    res = runs[result_col]
    modal = runs[nav_col].map(modal_results(runs, nav_col, result_col))
    if isinstance(outcome, (list, tuple)):
        keep = res.isin(outcome)
    elif outcome == "all":
        keep = pd.Series(True, index=runs.index)
    elif outcome == "success":
        keep = res == "Success"
    elif outcome == "failure":
        keep = res != "Success"
    elif outcome == "modal":
        keep = res == modal
    else:
        raise ValueError(f"unknown outcome filter {outcome!r} (all, success, failure, modal or a list of results)")
    if exclude_modal:
        keep &= res != modal
    return runs[keep]


def select_joint(runs: pd.DataFrame, navigators: Sequence[str], group_cols: Sequence[str] | str,
                 nav_col: str = "algorithm", dist_col: str = "dist") -> Optional[Tuple[float, Any, List[pd.Series]]]:
    """(summed distance, group key, one row per navigator) of the group (e.g. episode) where every navigator has
    runs and the summed ``dist_col`` of each navigator's closest run is smallest; None if no group has them all."""
    best = None
    for key, sub in runs.groupby(group_cols):
        if not set(navigators) <= set(sub[nav_col]):
            continue
        rows = [sub[sub[nav_col] == n].sort_values(dist_col).iloc[0] for n in navigators]
        score = sum(r[dist_col] for r in rows)
        if best is None or score < best[0]:
            best = (score, key, rows)
    return best


def select_per_outcome(runs: pd.DataFrame, navigators: Sequence[str], columns: Sequence[str],
                       nav_col: str = "algorithm", result_col: str = "result",
                       dist_col: str = "dist") -> List[Tuple[str, str, int, pd.Series]]:
    """[(navigator, result, number of such runs, row)]: for each navigator and each of its results, the run closest
    to the median of the navigator's runs with that result (IQR and median over those runs only)."""
    out = []
    for nav in navigators:
        for res, sub in runs[runs[nav_col] == nav].groupby(result_col):
            sub = sub.copy()
            sub[dist_col] = metric_distances(sub, columns, nav_col).fillna(0)
            out.append((nav, res, len(sub), sub.sort_values(dist_col).iloc[0]))
    return out


# ----------------------------------------------------------------------------------------------- one run
def load_run(file: Path, run: int, expected_result: Optional[str] = None) -> Tuple[str, Dict[str, Any], str]:
    """(bag key, run data, result) of run ``run`` in the extraction pickle ``file``; checks the extraction's result
    against ``expected_result`` (the metrics row's), so a metrics row is never drawn with another run's data."""
    data = pickle.loads(Path(file).read_bytes())
    keys = [k for k in data if _run_id(k, -1) == int(run)]
    if len(keys) != 1:
        raise KeyError(f"{file}: {len(keys)} runs numbered {run} (bag keys {list(data)[:3]}...)")
    key = keys[0]
    result = data[key].get("result")
    result = str(result.iloc[0, 0]) if isinstance(result, pd.DataFrame) and len(result) else ""
    if expected_result is not None and result and result != expected_result:
        raise ValueError(f"{file} run {run}: extraction says {result!r}, metrics say {expected_result!r}")
    return key, data[key], result


def room_limits(run: Dict[str, Any], margin: float = ROOM_MARGIN) -> Optional[List[float]]:
    """[xmin, xmax, ymin, ymax] of the extraction's obstacles (the walls) plus ``margin``; None without obstacles."""
    ob = run.get("obstacles")
    if ob is None or not len(ob) or not {"x", "y"} <= set(ob.columns):
        return None
    return [ob.x.min() - margin, ob.x.max() + margin, ob.y.min() - margin, ob.y.max() + margin]


def plot_run(key: str, run: Dict[str, Any], stem: Path, *, time_freq: float = 0.1, fontsize: int = 14,
             sizes: Optional[Dict[str, Any]] = None, ax_limits: Any = "auto", legend: bool = False,
             width: float = 6.5, use_odometry: bool = False, bbox_pad_inches: float = 0.05) -> None:
    """One run as ``plot_trajectories`` plots it with ``plot_single``: ``stem.mp4`` and the last frame ``stem.png``.
    The figure takes the aspect of the axis limits (``auto``: the room) instead of the CLI's 10 x 10 in."""
    lim = room_limits(run) if ax_limits == "auto" else ax_limits
    left, right, bottom, top = 0.17, 0.98, 0.07, 0.99
    height = width if lim is None else \
        (right - left) * width * (lim[3] - lim[2]) / ((top - bottom) * (lim[1] - lim[0]))
    fig, ax = plt.subplots(figsize=(width, round(height * 50) / 50))
    fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top)
    ani = plot_experiment_single({key: run}, key, ax, fig, time_freq=time_freq, animate=True, fontsize=fontsize,
                                 ax_limits=lim, sizes=sizes, use_odometry=use_odometry)
    if not legend and ax.get_legend() is not None:
        ax.get_legend().remove()
    stem.parent.mkdir(parents=True, exist_ok=True)
    save_animation_outputs(ani, stem, fps=int(round(1 / time_freq)), output_formats=["mp4"],
                           preferred_writer="ffmpeg")
    fig.savefig(stem.with_suffix(".png"), bbox_inches=pu.get_bbox_for_figure(fig, ax), pad_inches=bbox_pad_inches,
                transparent=True, format="png")
    plt.close(fig)


def _plot_job(job: Tuple[Path, int, Optional[str], Path, Dict[str, Any]]) -> str:
    """Worker: plot one panel's run (one process per run: the plots are single-threaded)."""
    file, run, expected, stem, opts = job
    key, data, _ = load_run(file, run, expected)
    plot_run(key, data, stem, **opts)
    return str(stem)


def plot_runs(jobs: Iterable[Tuple[Path, int, Optional[str], Path, Dict[str, Any]]], processes: int = 4) -> None:
    """Plot (extraction file, run, expected result, stem, plot_run options) jobs in parallel (each ~3 GB)."""
    jobs = list(jobs)
    if not jobs:
        return
    with ProcessPoolExecutor(max(1, min(processes, len(jobs)))) as pool:
        for stem in pool.map(_plot_job, jobs):
            print("plotted", stem, flush=True)


# ----------------------------------------------------------------------------------------------- composite
def probe(path: Path) -> Tuple[int, int, float]:
    """(width, height, duration) of a video."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height:format=duration", "-of", "json", str(path)],
                         check=True, capture_output=True, text=True).stdout
    j = json.loads(out)
    return j["streams"][0]["width"], j["streams"][0]["height"], float(j["format"]["duration"])


def caption_lines(result: str, values: Sequence[str], per_line: int) -> str:
    """The outcome, then ``values`` (already formatted) ``per_line`` to a line."""
    lines = [OUTCOME_LABELS.get(result, result)]
    lines += [",  ".join(values[i:i + per_line]) for i in range(0, len(values), per_line)]
    return "\n".join(lines)


def compose(path: Path, title: str, clips: Sequence[Path], panel_titles: Sequence[str], captions: Sequence[str],
            failed: Sequence[bool], max_width: int = 1920, max_panel_height: int = 860,
            font: Optional[str] = None) -> None:
    """``clips`` side by side in ``path`` (H.264): ``title`` and a clock on top, each panel's title above it and,
    from the panel's last frame on, its caption (red when ``failed``); the last frame held 2 s."""
    n = len(clips)
    font = font or font_manager.findfont("DejaVu Sans")
    w, h, _ = probe(clips[0])
    ph = int(min(max_panel_height, max_width / (n * w / h))) // 2 * 2
    n_lines = max(c.count("\n") + 1 for c in captions)
    fs_title, fs_text = (26, 17) if n <= 3 else (21, 14)
    pad = 16 + fs_title + 14 + n_lines * (fs_text + 7)
    with tempfile.TemporaryDirectory(prefix="representative_runs_") as tmp:
        chains, args = [], ["ffmpeg", "-v", "error", "-y"]
        for i, (clip, head, text, bad) in enumerate(zip(clips, panel_titles, captions, failed)):
            args += ["-i", str(clip)]
            Path(tmp, f"title{i}.txt").write_text(head)
            Path(tmp, f"out{i}.txt").write_text(text)
            dur = probe(clip)[2]
            chains.append(
                f"[{i}:v]scale=-2:{ph},pad=iw:ih+{pad}:0:{pad}:white,"
                f"drawtext=fontfile={font}:expansion=none:textfile={tmp}/title{i}.txt:fontsize={fs_title}:"
                f"x=(w-text_w)/2:y=12,"
                f"drawtext=fontfile={font}:expansion=none:textfile={tmp}/out{i}.txt:fontsize={fs_text}:"
                f"fontcolor={FAIL_COLOR if bad else 'black'}:line_spacing=6:x=(w-text_w)/2:y={16 + fs_title + 10}:"
                f"enable='gte(t,{dur - 0.15:.2f})'[v{i}]")
        Path(tmp, "head.txt").write_text(title)
        stack = "".join(f"[v{i}]" for i in range(n)) + f"hstack=inputs={n}[h]"
        final = (f"[h]pad=iw:ih+56:0:56:white,"
                 f"drawtext=fontfile={font}:expansion=none:textfile={tmp}/head.txt:fontsize=28:x=(w-text_w)/2:y=14,"
                 f"drawtext=fontfile={font}:text='t = %{{eif\\:t\\:d}} s':fontsize=22:fontcolor=0x52514e:"
                 f"x=w-text_w-24:y=18,"
                 f"tpad=stop_mode=clone:stop_duration=2,pad=ceil(iw/2)*2:ceil(ih/2)*2:0:0:white[out]")
        args += ["-filter_complex", ";".join(chains + [stack, final]), "-map", "[out]", "-c:v", "libx264",
                 "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "medium", "-movflags", "+faststart", str(path)]
        subprocess.run(args, check=True)


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").lower()


# ----------------------------------------------------------------------------------------------- CLI
def load_metric_runs(metrics_root: Path, navigators: Sequence[str]) -> pd.DataFrame:
    """Every run of ``navigators`` under ``metrics_root``, with ``rel`` (its pickle's path relative to the root, the
    same as its extraction's under the extraction root)."""
    frames = []
    for f in sorted(Path(metrics_root).rglob("*.pickle")):
        d = pd.read_pickle(f)
        if not isinstance(d, pd.DataFrame) or d.empty or "algorithm" not in d:
            continue
        d = d[d["algorithm"].isin(navigators)].copy()
        d["rel"] = str(f.relative_to(metrics_root))
        frames.append(d)
    if not frames:
        raise FileNotFoundError(f"no metric pickles of {list(navigators)} under {metrics_root}")
    return pd.concat(frames, ignore_index=True)


def extraction_file(rel: str, roots: Sequence[Path]) -> Path:
    """The extraction pickle at ``rel`` under exactly one of ``roots``."""
    found = [Path(r) / rel for r in roots if (Path(r) / rel).exists()]
    if len(found) != 1:
        raise FileNotFoundError(f"{rel}: found under {len(found)} of the extraction roots {list(roots)}")
    return found[0]


def match_episodes(experiments: pd.Series, patterns: Optional[Sequence[str]]) -> pd.Series:
    """Rows whose experiment (``<env>/<episode>``) matches one of the glob ``patterns`` (all rows if none)."""
    if not patterns:
        return pd.Series(True, index=experiments.index)
    return experiments.astype(str).apply(lambda e: any(fnmatch.fnmatchcase(e, p) for p in patterns))


def build_video(runs: pd.DataFrame, spec: Dict[str, Any], cfg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Choose the panels of one video: {name, title, score, panels: [{title, navigator, row, ...}]}."""
    navs = spec.get("navigators", cfg["navigators"])
    names = {**cfg.get("navigator_names", {}), **spec.get("navigator_names", {})}
    columns = spec.get("metrics", cfg["metrics"])
    g = runs[runs["algorithm"].isin(navs) & match_episodes(runs["experiment"], spec.get("episodes"))]
    totals = g.groupby("algorithm").size()
    g = filter_outcome(g, spec.get("outcome", "all"), spec.get("exclude_modal", False)).copy()
    if g.empty:
        print(f"skip {spec['name']}: no runs left after the episode / outcome filters", flush=True)
        return None
    panels, score = [], np.nan
    mode = spec.get("panels", "joint")
    if mode == "joint":
        g["dist"] = metric_distances(g, columns, "algorithm")
        best = select_joint(g, navs, "experiment")
        if best is None:
            print(f"skip {spec['name']}: no episode where every navigator has a run", flush=True)
            return None
        score, episode, rows = best
        for nav, r in zip(navs, rows):
            panels.append(dict(title=names.get(nav, nav), navigator=nav, row=r))
        title = spec.get("title", spec["name"]) + f", {episode}"
    elif mode == "per_outcome":
        for nav, res, n, r in select_per_outcome(g, navs, columns):
            label = f"{names.get(nav, nav)}: {OUTCOME_LABELS.get(res, res)} ({n}/{totals.get(nav, n)})"
            panels.append(dict(title=label, navigator=nav, row=r))
        title = spec.get("title", spec["name"])
    else:
        raise ValueError(f"{spec['name']}: panels must be joint or per_outcome, not {mode!r}")
    return dict(name=spec["name"], title=title, score=score, panels=panels, metrics=list(columns),
                captions=spec.get("captions", cfg.get("captions", {})))


def panel_caption(row: pd.Series, captions: Dict[str, str], per_line: int) -> str:
    values = [fmt.format(row[col]) for col, fmt in captions.items() if col in row and pd.notna(row[col])]
    return caption_lines(str(row["result"]), values, per_line)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config-file", type=Path, required=True, help="representative_runs YAML")
    ap.add_argument("--output-dir", type=Path, default=Path("representative_runs"))
    ap.add_argument("--only", default=None, help="comma-separated video names (default: all)")
    ap.add_argument("--reuse", action="store_true",
                    help="keep the per-run animations already plotted (complete = last-frame png written)")
    ap.add_argument("--jobs", type=int, default=4, help="runs plotted in parallel (each takes ~3 GB)")
    argcomplete.autocomplete(ap)
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config_file.read_text())
    base = args.config_file.resolve().parent
    root = (base / cfg["metrics_root"]).resolve()
    ext_roots = [(base / r).resolve() for r in cfg["extracted_roots"]]
    navs_all = sorted({n for v in cfg["videos"] for n in v.get("navigators", cfg["navigators"])})
    runs = load_metric_runs(root, navs_all)
    opts = dict(time_freq=cfg.get("time_freq", 0.1), fontsize=cfg.get("fontsize", 14),
                sizes=cfg.get("marker_sizes"), ax_limits=cfg.get("ax_limits", "auto"),
                legend=cfg.get("legend", False), use_odometry=cfg.get("use_odometry", False))
    only = set(args.only.split(",")) if args.only else None

    videos = []
    for spec in cfg["videos"]:
        if only and spec["name"] not in only:
            continue
        v = build_video(runs, spec, cfg)
        if v is None:
            continue
        for k, p in enumerate(v["panels"]):
            p["file"] = extraction_file(p["row"]["rel"], ext_roots)
            p["stem"] = args.output_dir / v["name"] / f"{k + 1}_{slug(p['title'])}"
        videos.append(v)

    todo = [(p["file"], int(p["row"]["run"]), str(p["row"]["result"]), p["stem"], opts)
            for v in videos for p in v["panels"]
            if not (args.reuse and p["stem"].with_suffix(".png").exists())]
    plot_runs(todo, args.jobs)

    sel_file = args.output_dir / "selection.json"
    selection = json.loads(sel_file.read_text()) if sel_file.exists() else {}
    for v in videos:
        n = len(v["panels"])
        per_line = 4 if n <= 3 else 2
        clips = [p["stem"].with_suffix(".mp4") for p in v["panels"]]
        failed = [str(p["row"]["result"]) != "Success" for p in v["panels"]]
        captions = [panel_caption(p["row"], v["captions"], per_line) for p in v["panels"]]
        path = args.output_dir / f"{v['name']}.mp4"
        compose(path, v["title"], clips, [p["title"] for p in v["panels"]], captions, failed)
        selection[v["name"]] = dict(
            video=str(path), title=v["title"], summed_distance=None if np.isnan(v["score"]) else float(v["score"]),
            metrics=v["metrics"],
            panels=[dict(title=p["title"], navigator=p["navigator"], experiment=str(p["row"]["experiment"]),
                         run=int(p["row"]["run"]), result=str(p["row"]["result"]), distance=float(p["row"]["dist"]),
                         values={c: (None if pd.isna(p["row"][c]) else float(p["row"][c])) for c in v["metrics"]},
                         extraction=str(p["file"]), clip=str(clip), duration=probe(clip)[2])
                    for p, clip in zip(v["panels"], clips)])
        print(f"written {path}", flush=True)
        for p in selection[v["name"]]["panels"]:
            print(f"  {p['title']:32} {p['experiment']} run {p['run']:2}  dist {p['distance']:.2f}  {p['result']}",
                  flush=True)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        sel_file.write_text(json.dumps(selection, indent=1))


if __name__ == "__main__":
    main()
