"""From per-rep values to one result for the set: summary, judgement, comparison with another set."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

RULES_PATH = Path(__file__).with_name("rules.json")
NO_SECOND_SET = "no second set yet"


def load_rules() -> dict:
    return json.loads(RULES_PATH.read_text())


def past(value: float, rule: dict) -> bool:
    return value > rule["threshold"] if rule["fault_when"] == "above" else value < rule["threshold"]


def summarize(values: dict[int, float | None], rule: dict | None = None) -> dict:
    """values: rep number -> value, or None when not measured."""
    ok = {rep: v for rep, v in values.items() if v is not None}
    out = {"median": None, "iqr": None, "reps_measured": len(ok), "reps_total": len(values),
           "reps_past_threshold": None, "typical_rep": None}
    if ok:
        median = float(np.median(list(ok.values())))
        q1, q3 = np.percentile(list(ok.values()), [25, 75])
        out.update(median=round(median, 3), iqr=round(float(q3 - q1), 3),
                   typical_rep=min(ok, key=lambda r: (abs(ok[r] - median), r)))
        if rule and rule["threshold"] is not None:
            out["reps_past_threshold"] = sum(past(v, rule) for v in ok.values())
    return out


def judge(summary: dict, rule: dict, config: dict) -> dict:
    """status: fault / no_fault / not_judged (with a reason)."""
    measured, total = summary["reps_measured"], summary["reps_total"]
    need = max(config["min_reps_measured"], math.ceil(total * config["min_share_measured"]))
    if measured < need:
        return {"status": "not_judged", "reason": f"only {measured} of {total} reps measured, {need} needed"}
    if rule["threshold"] is None:
        return {"status": "not_judged", "reason": rule["threshold_missing_reason"]}
    showing = summary["reps_past_threshold"]
    fault = showing / measured >= rule["min_share"]
    return {"status": "fault" if fault else "no_fault", "reason": f"{showing} of {measured} reps"}


def compare(previous: dict | None, current: dict, rule: dict) -> dict:
    """previous / current: {"summary", "judgement"} of the same rule on two sets."""
    out = {"rule_id": rule["rule_id"], "previous_median": None, "median": current["summary"]["median"],
           "result": "couldn't compare", "reason": ""}
    if previous is None:
        out["reason"] = NO_SECOND_SET
        return out
    out["previous_median"] = previous["summary"]["median"]
    for name, item in (("first", previous), ("second", current)):
        if item["judgement"]["status"] == "not_judged":
            out["reason"] = f"the {name} set was not judged: {item['judgement']['reason']}"
            return out
    if rule["same_band"] is None:
        out["reason"] = "how big a change counts is not set yet"
        return out
    change = out["median"] - out["previous_median"]
    better = change < 0 if rule["fault_when"] == "above" else change > 0
    out["result"] = "same" if abs(change) <= rule["same_band"] else "improved" if better else "worse"
    return out
