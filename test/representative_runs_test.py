import numpy as np
import pandas as pd
import pytest

import social_evaluation.representative_runs_ as rr


def _runs():
    # two navigators, two episodes, three runs each; metric m1 and m2
    rows = []
    for nav, shift in (("a", 0.0), ("b", 10.0)):
        for ep in ("env/ep_1", "env/ep_2"):
            for run, (m1, m2) in enumerate([(1.0, 1.0), (2.0, 2.0), (9.0, 3.0)], start=1):
                bump = 0.5 if ep == "env/ep_2" else 0.0
                rows.append(dict(algorithm=nav, experiment=ep, run=run, m1=m1 + shift + bump, m2=m2,
                                 result="Success" if run < 3 else "Failure: Timeout"))
    return pd.DataFrame(rows)


def test_distances_scale_by_iqr_around_group_median():
    g = pd.DataFrame(dict(algorithm=["a"] * 3, m1=[0.0, 1.0, 4.0]))
    d = rr.metric_distances(g, ["m1"], "algorithm")
    iqr = 2.5 - 0.5
    np.testing.assert_allclose(d, [1 / iqr, 0.0, 3 / iqr])


def test_distances_fall_back_to_std_and_skip_nan():
    g = pd.DataFrame(dict(algorithm=["a"] * 3, m1=[1.0, 1.0, 1.0], m2=[0.0, np.nan, 2.0]))
    d = rr.metric_distances(g, ["m1", "m2"], "algorithm")
    assert d.iloc[1] == 0.0      # NaN adds nothing, m1 equal to the median
    assert np.isfinite(d).all()


def test_filter_outcome_modes():
    g = _runs()
    assert (rr.filter_outcome(g, "success").result == "Success").all()
    assert (rr.filter_outcome(g, "failure").result != "Success").all()
    assert (rr.filter_outcome(g, "modal").result == "Success").all()       # 4 of 6 runs succeed
    assert len(rr.filter_outcome(g, "failure", exclude_modal=True)) == 4
    assert rr.filter_outcome(g, "all", exclude_modal=True).result.eq("Failure: Timeout").all()
    with pytest.raises(ValueError):
        rr.filter_outcome(g, "sometimes")


def test_select_joint_picks_one_episode_for_every_navigator():
    g = _runs()
    g = g[g.result == "Success"].copy()
    g["dist"] = rr.metric_distances(g, ["m1", "m2"], "algorithm")
    score, episode, rows = rr.select_joint(g, ["a", "b"], "experiment")
    assert {r.experiment for r in rows} == {episode}
    assert [r.algorithm for r in rows] == ["a", "b"]
    # the medians of a/b sit between the episodes' runs: both episodes tie, the first is kept
    assert episode == "env/ep_1"
    assert score == pytest.approx(sum(r.dist for r in rows))
    assert rr.select_joint(g, ["a", "missing"], "experiment") is None


def test_select_per_outcome_one_panel_per_result():
    g = _runs()
    out = rr.select_per_outcome(g, ["a", "b"], ["m1", "m2"])
    assert [(nav, res, n) for nav, res, n, _ in out] == [
        ("a", "Failure: Timeout", 2), ("a", "Success", 4),
        ("b", "Failure: Timeout", 2), ("b", "Success", 4)]
    assert all(row.algorithm == nav and row.result == res for nav, res, _, row in out)


def test_match_episodes_globs():
    e = pd.Series(["far/far_episode_1", "spawn/spawn_episode_2", "crossing/crossing_episode_1"])
    assert rr.match_episodes(e, ["far/*", "spawn/*"]).tolist() == [True, True, False]
    assert rr.match_episodes(e, None).all()


def test_caption_lines():
    assert rr.caption_lines("Failure: Timeout", ["a", "b", "c"], 2) == "timeout\na,  b\nc"
    assert rr.caption_lines("Success", [], 4) == "success"
