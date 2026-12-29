"""Local page for solo practice sets. Run from the repo root:  streamlit run app.py

Only the page lives here; the analysis is in spike/. The open set and screen are kept in the address, so a
refresh does not lose them.
"""
import hashlib
import io
import json
import zipfile
from pathlib import Path

import streamlit as st

from spike.pipeline import ACTIONS, judge_set, process_set
from spike.pose_video import DATA_DIR
from utils import sanitize_filename_component

UPLOADS = DATA_DIR / "uploads"
NEEDS = {
    "approach_footwork": "No ball. Needs room for your full approach.",
    "full_approach": "Approach, jump and swing. Needs room to run and jump.",
}
state, params = st.session_state, st.query_params
st.set_page_config(page_title="Spike practice", page_icon="🏐", layout="wide")


@st.cache_data(show_spinner=False)
def load_result(name: str, modified: float) -> dict:
    return json.loads((DATA_DIR / name / "result.json").read_text())


def get_result(name: str) -> dict | None:
    path = DATA_DIR / name / "result.json"
    return load_result(name, path.stat().st_mtime) if name in saved_sets() else None


def saved_sets() -> list[str]:
    return sorted(p.parent.name for p in DATA_DIR.glob("*/result.json"))


def go(screen: str, **values) -> None:
    params["screen"] = screen
    for key, value in values.items():
        if value:
            params[key] = value
        elif key in params:
            del params[key]
    st.rerun()


def removed_reps(name: str) -> set[int]:
    return state.setdefault("removed", {}).setdefault(name, set())


def save_upload(upload) -> Path:
    """The content hash keeps two sets apart when a phone gives them the same file name."""
    data = upload.getbuffer()
    stem, suffix = upload.name.rsplit(".", 1)
    name = sanitize_filename_component(stem, max_len=40) or "set"
    path = UPLOADS / f"{name}_{hashlib.sha256(data).hexdigest()[:8]}.{suffix.lower()}"
    UPLOADS.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_bytes(data)
    return path


def setup_screen() -> None:
    previous = get_result(params.get("previous", ""))
    st.title("Next set" if previous else "What are you working on?")
    if previous:
        action, arm = previous["input"]["action"], previous["input"]["hitting_arm"]
        st.write(f"Same action and focus as your last set: **{ACTIONS[action]}**, {arm} arm.")
        if st.button("Start over with a new action"):
            go("setup", previous=None, set=None)
    else:
        action = st.radio("Action", list(ACTIONS), format_func=ACTIONS.get, captions=[NEEDS[a] for a in ACTIONS], index=1)
        arm = st.radio("Hitting arm", ["right", "left"], format_func=str.capitalize, horizontal=True)
    with st.expander("How to film", expanded=not previous):
        st.markdown(
            "- Prop your phone at hip height, side-on, 4–6 m away.\n"
            "- Keep your whole body in view from the first step to the landing.\n"
            "- Film at 60 fps if you can, with nobody else in the picture.\n"
            "- Do 10–20 reps. Walk back to the same mark and pause before each one.")
    upload = st.file_uploader("Upload your set (MP4 or MOV, up to 5 minutes)", type=["mp4", "mov"])
    if upload and st.button("Find my reps", type="primary"):
        bar = st.progress(0.0, "Tracking your body…")
        try:
            _, folder = process_set(save_upload(upload), action, arm,
                                    progress=lambda f: bar.progress(f, f"Tracking your body… {f:.0%}"))
        except ValueError as error:
            st.error(f"This video could not be used. {error}")
            return
        go("reps", set=folder.name)
    choices = [s for s in saved_sets() if s != params.get("previous")]
    if previous:   # only sets of the same action and arm can be compared
        choices = [s for s in choices if (r := get_result(s)) and
                   (r["input"]["action"], r["input"]["hitting_arm"]) == (action, arm)]
    if choices:
        st.divider()
        name = st.selectbox("Or open a set that is already processed", choices)
        if st.button("Open"):
            go("reps", set=name)


def reps_screen(name: str, result: dict) -> None:
    count = len(result["reps"])
    st.title(f"We found {count} rep{'' if count == 1 else 's'}")
    removed = removed_reps(name)
    if not count:
        st.warning("No reps found. Check that your whole body is in view and that each rep ends in a jump.")
    else:
        st.write("Leave out any that aren't real reps.")
    columns = st.columns(4)
    for i, rep in enumerate(result["reps"]):
        number = rep["rep"]
        with columns[i % 4]:
            st.video(str(DATA_DIR / name / rep["clip"]), loop=True, autoplay=True, muted=True)
            if not st.checkbox(f"Count rep {number}", value=number not in removed, key=f"keep-{name}-{number}"):
                removed.add(number)
            else:
                removed.discard(number)
    others = result["other_movements"]
    if others:
        with st.expander(f"{len(others)} other movements were not counted as reps"):
            st.dataframe([{"Time (s)": round(o["t_ms"] / 1000, 1), "Why not": o["reason"]} for o in others],
                         hide_index=True, width="stretch")
    left, right = st.columns([1, 5])
    if left.button("See results", type="primary", disabled=len(removed) == count):
        go("results")
    if right.button("Use another video"):
        go("setup", set=None)


def results_screen(name: str, result: dict) -> None:
    removed = removed_reps(name)
    previous_name = params.get("previous", "")
    before = get_result(previous_name)
    outcome = judge_set(result, removed, judge_set(before, removed_reps(previous_name)) if before else None)
    item = outcome["judged"][outcome["focus"]["rule_id"]]
    rule, summary, judgement = item["rule"], item["summary"], item["judgement"]
    status = judgement["status"]

    st.caption(f"{ACTIONS[result['input']['action']]} · {result['input']['hitting_arm']} arm")
    st.title({"fault": f"Next set, focus on: {rule['cue']}", "no_fault": f"Looking good: {rule['cue']}",
              "not_judged": rule["cue"]}[status])
    text, replay = st.columns([3, 2], gap="large")
    with text:
        st.write(rule["why"])
        if status == "not_judged":
            st.info(f"Not judged: {judgement['reason']}.")
        else:
            st.subheader(f"{judgement['reason']} showed it")
        st.caption(f"Cue and wording: {rule['status']}.")
        if summary["median"] is not None:
            a, b, c = st.columns(3)
            a.metric("Reps measured", f"{summary['reps_measured']} of {summary['reps_total']}")
            b.metric("Typical last step ÷ step before", f"{summary['median']:.2f}")
            step = outcome["set_summary"].get("last_step_ms", {}).get("median")
            c.metric("Typical last step", f"{step:.0f} ms" if step is not None else "–")
            st.caption("Below 1 means your last step was quicker than the one before it. "
                       "These are measurements, not a verdict.")
        st.subheader("Compared with your last set")
        comparison = outcome["comparison"]
        if comparison["result"] == "couldn't compare":
            st.write(f"Couldn't compare: {comparison['reason']}.")
        else:
            st.write(f"**{comparison['result'].capitalize()}**: {comparison['previous_median']:.2f} → "
                     f"{comparison['median']:.2f}")
    with replay:
        typical = summary["typical_rep"]
        clips = {rep["rep"]: rep["clip"] for rep in result["reps"] if rep["rep"] not in removed}
        if clips:
            st.subheader("Watch a rep")
            # The typical rep is in the key so the menu goes back to it when leaving reps out changes it.
            shown = st.selectbox("Rep to watch", list(clips), index=list(clips).index(typical) if typical else 0,
                                 format_func=lambda n: f"Rep {n} (typical rep)" if n == typical else f"Rep {n}",
                                 key=f"watch-{name}-{typical}")
            st.video(str(DATA_DIR / name / clips[shown]), loop=True, autoplay=True, muted=True)

    st.subheader("Every rep")
    rows = []
    for rep in result["reps"]:
        if rep["rep"] in removed:
            continue
        rhythm, last = rep["metrics"][rule["metric_id"]], rep["metrics"].get("last_step_ms", {})
        if rhythm["status"] != "measured":
            verdict = f"Couldn't measure: {rhythm['reason']}"
        elif status == "not_judged":
            verdict = "Measured, not judged"
        else:
            above = rhythm["value"] > rule["threshold"]
            verdict = "Work on it" if above == (rule["fault_when"] == "above") else "Good"
        rows.append({"Rep": rep["rep"], "Result": verdict, "Last step ÷ step before": rhythm["value"],
                     "Last step (ms)": last.get("value")})
    st.dataframe(rows, hide_index=True, width="stretch",
                 column_config={"Last step ÷ step before": st.column_config.NumberColumn(format="%.2f"),
                                "Last step (ms)": st.column_config.NumberColumn(format="%.0f")})
    for note in result["limitations"]:
        st.caption(note)

    a, b, c, d = st.columns(4)
    if a.button("Do my next set", type="primary"):
        go("setup", previous=name, set=None)
    if b.button("Back to reps"):
        go("reps")
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as z:
        for rep in result["reps"]:
            if rep["rep"] not in removed:
                z.write(DATA_DIR / name / rep["clip"], rep["clip"])
    c.download_button("Download rep clips", archive.getvalue(), f"{name}_reps.zip")
    saved = {**result, "input": {**result["input"], "removed_reps": sorted(removed)}, "set_result": outcome}
    d.download_button("Download results", json.dumps(saved, indent=1), f"{name}_result.json")


current = params.get("set", "")
opened = get_result(current)
screen = params.get("screen", "setup")
if opened and screen == "reps":
    reps_screen(current, opened)
elif opened and screen == "results":
    results_screen(current, opened)
else:
    setup_screen()
