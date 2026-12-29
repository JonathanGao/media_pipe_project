"""Clicks through the page on a made-up processed set (no video needed)."""
import json

import pytest
from streamlit.testing.v1 import AppTest

import spike.pose_video
from spike.pipeline import analyze, judge_set
from tests.test_spike import make_track
from utils import PROJECT_ROOT


@pytest.fixture
def page(tmp_path, monkeypatch):
    for name in ("first", "second"):
        result = analyze(make_track(7), "full_approach", "right")
        (tmp_path / name).mkdir()
        for rep in result["reps"]:
            rep["clip"] = f"rep{rep['rep']}.mp4"
            (tmp_path / name / rep["clip"]).write_bytes(f"{name}{rep['rep']}".encode())  # Streamlit needs them to differ
        result["set_result"] = judge_set(result)
        (tmp_path / name / "result.json").write_text(json.dumps(result))
    monkeypatch.setattr(spike.pose_video, "DATA_DIR", tmp_path)
    return AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30).run()


def press(page, label):
    next(b for b in page.button if b.label == label).click()
    page.run()
    assert not page.exception
    return page


def text(page):
    return " ".join(e.value for kind in ("title", "markdown", "info", "caption") for e in getattr(page, kind))


def test_whole_flow(page):
    press(page, "Open")
    assert "We found 7 reps" in text(page)
    page.checkbox[0].uncheck().run()
    press(page, "See results")
    assert "Not judged: cutoff pending coach review." in text(page)
    assert "Couldn't compare: no second set yet." in text(page)
    assert "provisional, pending coach review" in text(page)
    assert page.metric[0].value == "6 of 6"
    press(page, "Back to reps")
    assert page.checkbox[0].value is False
    page.checkbox[1].uncheck().run()
    press(page, "See results")
    assert "Not judged: only 5 of 5 reps measured, 6 needed." in text(page)
    press(page, "Do my next set")
    assert page.selectbox[0].options == ["second"]
    press(page, "Open")
    press(page, "See results")
    assert "Couldn't compare: the first set was not judged" in text(page)


def test_choose_rep_to_watch(page):
    press(page, "Open")
    page.checkbox[0].uncheck().run()
    press(page, "See results")
    menu = page.selectbox[0]
    typical = menu.value
    assert menu.options == [f"Rep {n} (typical rep)" if n == typical else f"Rep {n}" for n in range(2, 8)]
    assert menu.options[menu.index].endswith("(typical rep)")
    shown = page.get("video")[0].proto.url
    menu.select(next(n for n in range(2, 8) if n != typical)).run()
    assert not page.exception
    assert page.get("video")[0].proto.url != shown
