"""Made-up movement with known answers, so the checks need no video. Run: python3 -m pytest tests"""
import copy

import numpy as np
import pytest

from spike import measurements as ms
from spike.pipeline import analyze, judge_set
from spike.pose_video import PoseTrack
from spike.reps import find_candidates
from spike.set_summary import compare, judge, load_rules, summarize

H = 500.0  # standing height in pixels


def make_track(reps=1, fps=60, last=0.25, before=0.5, jump=True, travel=True, mirror=False):
    """Right-hander moving right: left foot set, right (big) step, left step, jump. Each rep lasts 8 s."""
    period, takeoff = 8.0, 4.0
    t = np.arange(0, reps * period, 1 / fps)
    xy, floor = np.zeros((len(t), 33, 2)), 900.0
    ramp = lambda u, a, b: np.clip((u - a) / (b - a), 0, 1)
    u = t % period
    c, b = takeoff - 0.25, takeoff - 0.25 - last          # last and second-last plants
    a = b - before                                        # front foot set
    go = 1.0 if travel else 0.0
    back = ramp(u, 5.6, 7.6)                              # walks back to the start mark
    left = 0.15 * ramp(u, a - 0.2, a) + 0.85 * ramp(u, c - 0.15, c)
    right = 0.75 * ramp(u, b - 0.25, b) + 0.15 * ramp(u, takeoff, takeoff + 0.2)
    left, right = go * left * (1 - back), go * right * (1 - back)
    air = np.clip((u - takeoff) / 0.5, 0, 1)
    lift = 4 * air * (1 - air) * 0.4 * H if jump else np.zeros_like(u)
    x0 = 400.0
    hip_x = x0 + (left + right) / 2 * H
    for side, x in ((0, left), (1, right)):
        for joint, dx, dy in ((27, 0, -30), (29, -15, 0), (31, 25, 0)):
            xy[:, joint + side] = np.c_[x0 + x * H + dx, floor + dy - lift]
        for joint, dy in ((23, -250), (25, -140), (11, -420), (13, -350), (15, -280)):
            xy[:, joint + side] = np.c_[hip_x, floor + dy - lift]
    xy[:, 0] = np.c_[hip_x, floor - 30 - H - lift]
    hand = np.exp(-((u - takeoff - 0.25) / 0.12) ** 2)
    xy[:, 16, 1] -= hand * 400
    if mirror:
        xy[:, :, 0] = 1900 - xy[:, :, 0]
        xy[:, 11:33] = xy[:, [j + 1 if j % 2 else j - 1 for j in range(11, 33)]]
    return PoseTrack(t * 1000, xy, np.ones((len(t), 33)), 1920, 1080, fps, np.array([]))


@pytest.mark.parametrize("fps", [30, 60])
def test_finds_every_rep_and_the_rhythm(fps):
    result = analyze(make_track(3, fps), "full_approach", "right")
    assert len(result["reps"]) == 3
    for rep in result["reps"]:
        assert rep["metrics"]["last_two_steps_rhythm"]["value"] == pytest.approx(0.5, abs=0.17)
        assert rep["metrics"]["last_step_ms"]["value"] == pytest.approx(250, abs=70)
        assert rep["events"]["takeoff"]["t_ms"] % 8000 == pytest.approx(4000, abs=100)


def test_slow_last_step_gives_a_higher_ratio():
    value = lambda **k: analyze(make_track(1, 60, **k), "full_approach", "right")["reps"][0]["metrics"][
        "last_two_steps_rhythm"]["value"]
    assert value(last=0.5, before=0.4) > 1 > value(last=0.2, before=0.6)


def test_left_hander_moving_left():
    track = make_track(1, mirror=True)
    assert analyze(track, "full_approach", "left")["reps"][0]["metrics"]["last_two_steps_rhythm"]["value"] == \
        pytest.approx(0.5, abs=0.1)
    wrong = analyze(track, "full_approach", "right")["reps"][0]["metrics"]["last_two_steps_rhythm"]
    assert wrong["status"] == "not_measured" and "order" in wrong["reason"]


def test_standing_arm_swing_and_standing_jump_are_not_reps():
    swing = find_candidates(make_track(1, jump=False, travel=False), "right")
    assert [c.is_rep for c in swing] == [False] and "no jump" in swing[0].reason
    jump = find_candidates(make_track(1, travel=False), "right")
    assert [c.is_rep for c in jump] == [False] and "without an approach" in jump[0].reason


def one_metric(track):
    return analyze(track, "full_approach", "right")["reps"][0]["metrics"]["last_two_steps_rhythm"]


def test_not_measured_reasons():
    hidden = make_track(1)
    hidden.vis[:, 29] = 0.1
    assert "hidden" in one_metric(hidden)["reason"]
    crowd = make_track(1)
    crowd.two_people_ms = np.array([3500.0])
    assert "someone else" in one_metric(crowd)["reason"]
    crowd.two_people_ms = np.array([7500.0])       # outside the evidence window: does not count
    assert one_metric(crowd)["status"] == "measured"


def test_lost_pose_is_never_filled_in():
    track = make_track(1)
    track.xy[(track.t_ms > 3450) & (track.t_ms < 3600)] = np.nan
    result = analyze(track, "full_approach", "right")
    assert all(r["metrics"]["last_two_steps_rhythm"]["status"] == "not_measured" for r in result["reps"])


def test_empty_video():
    track = make_track(1)
    track.xy[:] = np.nan
    result = analyze(track, "full_approach", "right")
    assert result["reps"] == []
    assert judge_set(result)["not_assessed"][0]["reason"].startswith("only 0 of 0")


@pytest.fixture
def rule_config():
    config = copy.deepcopy(load_rules())
    config["rules"][0].update(threshold=0.7, same_band=0.05)
    return config["rules"][0], config


def judged(values, rule, config):
    summary = summarize(dict(enumerate(values, 1)), rule)
    return {"summary": summary, "judgement": judge(summary, rule, config)}


def test_one_bad_rep_is_not_a_habit(rule_config):
    assert judged([0.5] * 6 + [1.5], *rule_config)["judgement"] == {"status": "no_fault", "reason": "1 of 7 reps"}
    assert judged([0.5] * 2 + [0.9] * 5, *rule_config)["judgement"] == {"status": "fault", "reason": "5 of 7 reps"}


def test_too_few_reps_and_missing_cutoff(rule_config):
    rule, config = rule_config
    assert judged([0.9] * 5 + [None] * 2, rule, config)["judgement"]["reason"] == "only 5 of 7 reps measured, 6 needed"
    assert judged([0.9] * 6 + [None] * 10, rule, config)["judgement"]["reason"] == \
        "only 6 of 16 reps measured, 8 needed"
    rule["threshold"] = None
    assert judged([0.9] * 7, rule, config)["judgement"] == \
        {"status": "not_judged", "reason": "cutoff pending coach review"}


def test_compare(rule_config):
    rule, config = rule_config
    first, better = judged([0.9] * 7, rule, config), judged([0.5] * 7, rule, config)
    assert compare(None, first, rule)["reason"] == "no second set yet"
    assert compare(first, better, rule)["result"] == "improved"
    assert compare(better, first, rule)["result"] == "worse"
    assert compare(first, first, rule)["result"] == "same"
    short = judged([0.9] * 3, rule, config)
    assert compare(first, short, rule)["result"] == "couldn't compare"


def test_shipped_rule_has_no_invented_cutoff():
    rule = load_rules()["rules"][0]
    assert rule["threshold"] is None and rule["coach"] is None and "provisional" in rule["status"]


def test_adding_a_measurement_needs_only_a_registry_entry():
    ms.register(id="dummy", label="", unit="ms", joints=(0,), actions=("full_approach",),
                events=("takeoff", "landing"), pad_ms=(0, 0))(lambda r: r.ms("landing") - r.ms("takeoff"))
    try:
        result = analyze(make_track(1), "full_approach", "right")
        assert result["reps"][0]["metrics"]["dummy"]["value"] == pytest.approx(500, abs=120)
        assert judge_set(result)["set_summary"]["dummy"]["reps_measured"] == 1
    finally:
        del ms.REGISTRY["dummy"]
