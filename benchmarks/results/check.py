"""Recalculate the headline figures from the three local CSV files."""

import csv
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent


def rows(name):
    with (ROOT / name).open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def index(records, key):
    result = {r["id"]: r for r in records if key in (r.get("mode"), r.get("group"))}
    if len(result) != sum(key in (r.get("mode"), r.get("group")) for r in records):
        raise ValueError(f"Duplicate task in {key}")
    return result


def main():
    delivery = rows("delivery.csv")
    raw, cv = (index(delivery, k) for k in ("raw", "cv"))
    replay = rows("replay.csv")
    if not (
        raw.keys() == cv.keys() == {r["id"] for r in replay}
        and len(raw) == len(replay) == 17
    ):
        raise ValueError("Unpaired delivery or replay records")
    common = [k for k in raw if raw[k]["solved"] == cv[k]["solved"] == "True"]
    for label, group in (("Codex", raw), ("CodeVerdict", cv)):
        solved = sum(r["solved"] == "True" for r in group.values())
        duration = mean(float(group[k]["seconds"]) for k in common)
        print(
            f"{label} {solved}/17, mean on {len(common)} paired successes {duration:.1f}s"
        )
    for era in ("old", "new"):
        outcomes = [r[era + "_outcome"] for r in replay]
        passed, wrong = outcomes.count("通过"), outcomes.count("漏放")
        seconds = [float(r[era + "_seconds"]) for r in replay]
        print(
            f"{era} replay {passed}/17, false releases {wrong}/{passed + wrong}, "
            f"mean {mean(seconds):.1f}s, median {median(seconds):.1f}s"
        )
    injected = rows("injected.csv")
    faults, controls = (index(injected, k) for k in ("fault", "control"))
    if not (
        faults.keys() == controls.keys() and len(faults) == 10 and len(injected) == 20
    ):
        raise ValueError("Unpaired injected faults or controls")
    ordinary = sum(r["ordinary_added"] == "True" for r in faults.values())
    hits = sum(r["target_hit"] == "True" for r in faults.values())
    blocked = sum(r["flagged"] == "True" for r in controls.values())
    overhead = [float(r["extra_seconds"]) for r in injected]
    print(
        f"Injected faults {ordinary}/10 branch, {hits}/10 isolated, "
        f"false blocks {blocked}/10, median overhead {median(overhead):.2f}s"
    )


if __name__ == "__main__":
    main()
