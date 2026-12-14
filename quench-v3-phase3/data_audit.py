"""Audit the validation tables for duplicate conditions and contradictory targets.

The two radial files describe some of the same nominal quenches (grade, diameter,
quenchant, radial position) with different target hardness values. Any error
statistic computed over both files is therefore computed over targets that
cannot both be right. This module lists those cases so the conflict is visible
rather than buried in a mean.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

DATA_DIR = Path(__file__).parent / "validation_data"
BAR_FILE = "jominy_and_bar_benchmarks.csv"
RADIAL_FILE = "radial_bar_expanded_24pts.csv"


def _pos(label):
    """Collapse the two files' radial-position labels to a common form."""
    text = str(label)
    if text.startswith("center"):
        return "center"
    if "mid" in text:
        return "mid"
    return text


def _read(name):
    with open(DATA_DIR / name, newline="") as fh:
        return list(csv.DictReader(fh))


def conflicts():
    """List nominal conditions that carry more than one target hardness."""
    entries = []
    for row in _read(BAR_FILE):
        if row["test_type"] != "radial_bar_core":
            continue
        entries.append(dict(
            source=BAR_FILE,
            key=(row["grade"], float(row["bar_diameter_mm"]), row["quenchant"], _pos("center_r0")),
            target=float(row["target_hrc"]),
            low=float(row["min_hrc"]),
            high=float(row["max_hrc"]),
        ))
    for row in _read(RADIAL_FILE):
        entries.append(dict(
            source=RADIAL_FILE,
            key=(row["grade"], float(row["bar_diameter_mm"]), row["quenchant"], _pos(row["radial_pos"])),
            target=float(row["target_hrc"]),
            low=float(row["min_hrc"]),
            high=float(row["max_hrc"]),
        ))

    grouped = defaultdict(list)
    for e in entries:
        grouped[e["key"]].append(e)

    out = []
    for key, group in grouped.items():
        targets = [g["target"] for g in group]
        if max(targets) - min(targets) > 0.01:
            out.append(dict(
                grade=key[0], diameter_mm=key[1], quenchant=key[2], position=key[3],
                spread_hrc=max(targets) - min(targets),
                targets=[dict(source=g["source"], target=g["target"], low=g["low"], high=g["high"]) for g in group],
            ))
    out.sort(key=lambda d: (d["grade"], d["diameter_mm"], d["quenchant"]))
    return out


def audit():
    """Summary dict used by the tests and the report."""
    found = conflicts()
    return {
        "n_conflicts": len(found),
        "conflicts": found,
        "n_conditions": sum(1 for _ in set(
            [(r["grade"], float(r["bar_diameter_mm"]), r["quenchant"], _pos("center_r0"))
             for r in _read(BAR_FILE) if r["test_type"] == "radial_bar_core"]
            + [(r["grade"], float(r["bar_diameter_mm"]), r["quenchant"], _pos(r["radial_pos"]))
               for r in _read(RADIAL_FILE)]
        )),
    }


if __name__ == "__main__":
    a = audit()
    print(f"{a['n_conflicts']} conflicting nominal conditions out of {a['n_conditions']}")
    for c in a["conflicts"]:
        detail = "; ".join(
            f"{t['source']}={t['target']:g} ({t['low']:g}-{t['high']:g})" for t in c["targets"]
        )
        print(f"  {c['grade']} {c['diameter_mm']:g} mm {c['quenchant']} {c['position']}: {detail}")
