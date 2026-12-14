# Trajectory Plots

`plot_trajectories` generates static trajectory images and optional animations
from extracted pickle files. It can plot each run independently and can also
plot aggregated trajectories for each experiment/algorithm pair.

## Usage

After converting ROS 2 bags to pickle files, inspect the available options with:

```bash
plot_trajectories -h # to see the help message
```

To run the code, you need to provide:

- A trajectory plotting config file.
- Either one extracted pickle file or a base directory containing per-experiment pickle files.
- The output directory where images and animations will be saved.

```bash
plot_trajectories \
  --pickle-file <path_to_pickle_file> \
  --config-file <path_to_config_file> \
  --output-dir <path_to_output_dir>
```

For per-experiment extraction outputs, load all pickles under a directory:

```bash
plot_trajectories \
  --pickle-base-path <path_to_pickle_directory> \
  --config-file config/trajectory_plots.yaml \
  --output-dir plotted_trajectories
```

The config file should contain the following information:

```yaml
# trajectory_plots.yaml
plot_single: true
plot_aggregated: false
plot_colorbar: false
time_freq: 0.1
use_odometry: false
save_fig: true
save_gif: true
save_webm: false
save_animation_formats:
  - gif
animation_writer: pillow
fontsize: 16
image_width_multi: 1.0
bbox_pad_inches: 0.05

experiments:
  experiment_1:
    name: "Experiment 1"
    path: "<path_to_experiment_1_pickle_file>"
    ax_limits: [-5, 5, -5, 5]
```

If `save_animation_formats` is set, supported values are `gif` and `webm`. GIF
output uses Pillow. WebM output requires an ffmpeg writer. Set `use_odometry` to
`true` to plot robot odometry instead of the `map_to_base_link` transform.

## Output

The command writes outputs under:

```bash
<output_dir>/<experiment_name>/<algorithm_name>/
```

For single-run plots, files are named `experiment_<id>.png`, `.gif`, or
`.webm`. For aggregate plots, files are named `aggregated_trajectories`.

## Example

The following is an example of the output of the code.

The following is the trajectory of the robot in the social navigation task.

![alt trajectory](images/experiment.png?raw=true)

The following is the animation of the trajectory of the robot in the social navigation task.
![alt animation](images/experiment.gif?raw=true)

## Representative runs side by side

`representative_runs` picks the most representative run of each navigator and
animates the chosen runs side by side in one video, for example to compare
navigators on the same scenario or to show one example of each kind of failure.

Every run is treated as a point in the space of a few metrics, each divided by
its inter-quartile range over the runs being compared. A navigator's
representative run is the one closest to the navigator's median point. A video
is filled in one of two ways:

- `panels: joint` (default): one panel per navigator, all from the same
  episode, so every navigator faces the same initial conditions. The episode
  chosen is the one where the summed distance of the navigators' closest runs
  is smallest.
- `panels: per_outcome`: one panel per (navigator, outcome), each panel being
  the run closest to the median of that navigator's runs with that outcome.

Before the selection, `outcome` (`all`, `success`, `failure`, `modal` or a list
of results) and `exclude_modal` restrict which runs are considered. `modal`
means each navigator's most frequent result.

Each run is plotted with the same single-run plot as `plot_trajectories`, with
the whole room in view: `<output>/<video>/<k>_<panel>.mp4` plus the last frame
as `.png`. ffmpeg then combines the panels into `<output>/<video>.mp4`. Above
each panel is the navigator's name. Once the panel's run has ended, its outcome
and the configured metrics appear. `<output>/selection.json` lists the chosen
runs, their distances and their bag keys.

The inputs are the metric pickles and the extraction pickles they were
computed from. `metrics_evaluation --base-path E --base-output-dir M` writes
`M/<rel>.pickle` for `E/<rel>.pickle`, and a row's `run` is the
`experiment_<run>` in its bag key.

```bash
representative_runs --config-file config/representative_runs.yaml --output-dir videos [--only crossing] [--reuse] [--jobs 4]
```

See `config/representative_runs.yaml` for the options: `metrics_root`,
`extracted_roots`, `navigators`, `navigator_names`, the selection `metrics`,
the `captions` format strings, the plotting options (`time_freq`, `fontsize`,
`legend`, `ax_limits`, `marker_sizes`), and the `videos` list. `--reuse` keeps
the per-run animations that are already plotted. Each plotting job takes about
3 GB of memory. The building blocks (`metric_distances`, `select_joint`,
`select_per_outcome`, `plot_run`, `compose`) can also be imported from
`social_evaluation.representative_runs_`.
