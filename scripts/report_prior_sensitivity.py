"""Tag the prior-sensitivity results, allowing for simulation noise.

    uv run python scripts/run_prior_sensitivity.py --assemble cells
    uv run python scripts/report_prior_sensitivity.py

Run both, in that order. The first checks and joins the twelve cells. This
script reads the cells from results/prior_sensitivity.json, replaces the
tags in that file and rewrites results/prior_sensitivity.md. It draws
nothing, and it is not part of the code version stamped on the cells, so it
can change without re-running them.

Noise. Each cell has an effective sample size (ESS) of about 200 to 300, so
its numbers carry simulation error. The posterior standard deviation sd is
taken as half the width of the 68% set. The approximate standard errors are
sd/sqrt(ESS) for a mean, 1.25 sd/sqrt(ESS) for a median and 1.5 sd/sqrt(ESS)
for an edge of a 68% set. These are the large-sample values for a normal
posterior. A margin that joins two numbers uses the sum of their standard
errors, an upper bound whatever their correlation.

A margin is the distance from the threshold, positive when the statement is
true. A cell is close when its margin is under two standard errors.

Tags.
- holds across the grid: true in every cell, and no cell is close;
- depends on the prior: true in some cells and false in others, and still so
  after the close cells are removed;
- not resolved by the simulation: everything else.
"""

from __future__ import annotations

import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import run_prior_sensitivity as rps  # noqa: E402

# Three statements stopped describing the published run when the lag decay of
# the prior was corrected (issue #57). They are restated here as what is true
# now, not in run_prior_sensitivity.py: that file is part of the code version
# stamped on the cells. The report lists the old wording.
RESTATED = {
    "The 68% set for that UK GDP response excludes zero at quarter 8": (
        "The 68% set for that UK GDP response contains zero at quarter 8",
        lambda c: rps._m(c, "uk_monpol", "uk_gdp", 8, "lo68") < 0
        < rps._m(c, "uk_monpol", "uk_gdp", 8, "hi68")),
    "Bank Rate is still more than half its impact rise 20 quarters after a "
    "monetary-policy tightening (ratio of medians)": (
        "Bank Rate is less than half its impact rise 20 quarters after a "
        "monetary-policy tightening (ratio of medians)",
        lambda c: rps._m(c, "uk_monpol", "bank_rate", 20)
        < 0.5 * rps._m(c, "uk_monpol", "bank_rate", 0)),
    "Global shocks' share of UK GDP variance after four quarters is within "
    "5 points of the paper's 40%": (
        "Global shocks' share of UK GDP variance after four quarters is more "
        "than 5 points from the paper's 40%",
        lambda c: abs(rps._f(c, "uk_gdp", "global") - 0.40) > 0.05),
}
rps.STATEMENTS[:] = [RESTATED.get(s[0], s) for s in rps.STATEMENTS]
assert all(s in rps.STATEMENTS for s in RESTATED.values())

HOLDS, DEPENDS = rps.HOLDS, rps.DEPENDS
UNRESOLVED = "not resolved by the simulation"
CLOSE = 2.0
SE_FACTOR = {"mean": 1.0, "median": 1.25, "lo68": 1.5, "hi68": 1.5}


def _se(cell: dict, stats: dict, stat: str) -> float:
    sd = (stats["hi68"] - stats["lo68"]) / 2
    return SE_FACTOR[stat] * sd / math.sqrt(cell["ess"])


def _irf(c, shock, var, h, stat="median"):
    """(value, standard error) of one response."""
    s = c["irf"][shock][var][f"h{h}"]
    return s[stat], _se(c, s, stat)


def _share(c, var, name):
    s = c["fevd"]["q4"][var][name]
    return s["mean"], _se(c, s, "mean")


def _below(x):
    return -x[0], x[1]


def _exceeds(x, y, scale=1.0):
    return x[0] - scale * y[0], x[1] + scale * y[1]


def _within(x, centre, width):
    return width - abs(x[0] - centre), x[1]


def _not(margin):
    return -margin[0], margin[1]


def _z(margin):
    m, se = margin
    return m / se if se > 0 else math.copysign(math.inf, m)


def _all(*margins):
    """The binding condition when every one must hold."""
    return min(margins, key=_z)


def _any(*margins):
    return max(margins, key=_z)


# One margin per statement, in the order of run_prior_sensitivity.STATEMENTS.
MARGINS = [
    lambda c: _all(*(_below(_irf(c, "uk_monpol", "uk_gdp", h))
                     for h in (4, 8, 20))),
    lambda c: _all(_below(_irf(c, "uk_monpol", "uk_gdp", 8, "lo68")),
                   _irf(c, "uk_monpol", "uk_gdp", 8, "hi68")),
    lambda c: _all(*(_below(_irf(c, "uk_monpol", "cpisa", h))
                     for h in (4, 8, 20))),
    lambda c: _below(_irf(c, "uk_monpol", "cpisa", 20, "hi68")),
    lambda c: _not(_exceeds(_irf(c, "uk_monpol", "bank_rate", 20),
                            _irf(c, "uk_monpol", "bank_rate", 0), 0.5)),
    lambda c: _irf(c, "world_supply", "uk_gdp", 4),
    lambda c: _below(_irf(c, "world_supply", "uk_gdp", 20)),
    lambda c: _all(_below(_irf(c, "world_supply", "uk_gdp", 20, "lo68")),
                   _irf(c, "world_supply", "uk_gdp", 20, "hi68")),
    lambda c: _not(_within(_share(c, "uk_gdp", "global"), 0.40, 0.05)),
    lambda c: _within(_share(c, "cpisa", "global"), 0.50, 0.05),
    lambda c: _exceeds(_share(c, "cpisa", "global"),
                       _share(c, "cpisa", "domestic")),
    lambda c: _any(*(_exceeds(_share(c, "uk_gdp", s),
                              _share(c, "uk_gdp", "uk_monpol"))
                     for s in ("uk_demand", "uk_supply"))),
]


def tag(z: dict) -> tuple[str, list[str]]:
    """Tag and close cells, from each cell's margin in standard errors."""
    close = [k for k in z if abs(z[k]) < CLOSE]
    clear = {z[k] > 0 for k in z if k not in close}
    if clear == {True, False}:
        return DEPENDS, close
    if clear == {True} and not close:
        return HOLDS, close
    return UNRESOLVED, close


def _row(margins: dict) -> dict:
    z = {k: _z(m) for k, m in margins.items()}
    label, close = tag(z)
    return {"margins": {k: {"margin": round(m, 6), "se": round(se, 6)}
                        for k, (m, se) in margins.items()},
            "smallest_margin_in_se": round(min(map(abs, z.values())), 1),
            "cells_within_2se": len(close), "close_cells": close,
            "clear_true": sum(z[k] > 0 for k in z if k not in close),
            "clear_false": sum(z[k] < 0 for k in z if k not in close),
            "tag": label}


def tag_statements(cells: dict) -> list[dict]:
    return [{k: v for k, v in s.items() if k != "tag"}
            | _row({k: margin(cells[k]) for k in rps.KEYS})
            for s, margin in zip(rps.tag_statements(cells), MARGINS,
                                 strict=True)]


def tag_signs(cells: dict) -> list[dict]:
    out = []
    for s in rps.tag_signs(cells):
        if not s["imposed"]:
            sign = math.copysign(1, s["published"])
            m = {}
            for k in rps.KEYS:
                v, se = _irf(cells[k], s["shock"], s["variable"], s["h"])
                m[k] = (sign * v, se)
            s = s | _row(m)
        out.append(s)
    return out


def _span(row) -> str:
    return f"{row['smallest_margin_in_se']:.1f}"


def markdown(r: dict) -> str:
    """run_prior_sensitivity's report with its two tag sections replaced."""
    n = len(rps.KEYS)
    tail = rps.markdown(r)
    tail = tail.replace("Generated by `scripts/run_prior_sensitivity.py`",
                        "Generated by `scripts/run_prior_sensitivity.py` and "
                        "`scripts/report_prior_sensitivity.py`")
    head, tail = tail.split("## Which statements depend on the prior\n", 1)
    tail = "## Median responses" + tail.split("## Median responses", 1)[1]
    ess = [c["ess"] for c in r["cells"].values()]
    L = [
        "## Which statements depend on the prior", "",
        f"Each cell has an effective sample size of {min(ess):.0f} to "
        f"{max(ess):.0f}, so its numbers carry simulation noise. A margin is "
        "the distance from a statement's threshold, in standard errors. A "
        "cell is close when its margin is under two.", "",
        f"- **{HOLDS}:** true in all {n} cells, and none is close.",
        f"- **{DEPENDS}:** true in some cells and false in others, and still "
        "so without the close cells.",
        f"- **{UNRESOLVED}:** everything else.", "",
        "The standard errors are approximate: sd/√ESS for a mean, "
        "1.25·sd/√ESS for a median and 1.5·sd/√ESS for an edge of a 68% set, "
        "with sd half the width of the 68% set. They assume a posterior "
        "close to normal. Where a margin joins two numbers their standard "
        "errors are added, an upper bound. A tag that rests on one clear cell "
        "is weak evidence.", "",
        "| Statement | True in | Smallest margin (SE) | Cells within 2 SE | "
        "Clearly true / false | Tag |", "|---|---|---|---|---|---|"]
    for s in r["statements"]:
        L.append(f"| {s['statement']} | {s['cells_true']} of {n} | {_span(s)} "
                 f"| {s['cells_within_2se']} | {s['clear_true']} / "
                 f"{s['clear_false']} | {s['tag']} |")
    L += ["", "The statements were written for the run published before the "
          "lag decay of the prior was corrected (issue #57). Three stopped "
          "being true of the published run and are restated above as what is "
          "true now. They used to read:", ""]
    L += [f"- {s}." for s in RESTATED]
    signs = r["response_signs"]
    free = [s for s in signs if not s["imposed"]]
    count = {t: sum(s["tag"] == t for s in free)
             for t in (HOLDS, DEPENDS, UNRESOLVED)}
    L += ["", "## Signs of the median responses", "",
          "UK GDP, UK CPI and Bank Rate after each of the six shocks, at "
          f"quarters 0, 4, 8 and 20. {len(signs) - len(free)} signs are "
          f"imposed. Of the other {len(free)}, {count[HOLDS]} hold across the "
          f"grid, {count[DEPENDS]} depend on the prior and "
          f"{count[UNRESOLVED]} are not resolved by the simulation. The last "
          "two groups are listed.", "",
          "| Shock | Variable | Quarter | Published | Range over the grid | "
          "Same sign in | Smallest margin (SE) | Cells within 2 SE | "
          "Clearly same / opposite | Tag |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for s in free:
        if s["tag"] == HOLDS:
            continue
        d = 1 if s["variable"] == "bank_rate" else 2
        L.append(
            f"| {rps.ref.LABELS[s['shock']]} | "
            f"{rps.ref.LABELS[s['variable']]} | {s['h']} | "
            f"{s['published']:.{d}f} | {s['min']:.{d}f} to {s['max']:.{d}f} | "
            f"{s['cells_same_sign']} of {n} | {_span(s)} | "
            f"{s['cells_within_2se']} | {s['clear_true']} / "
            f"{s['clear_false']} | {s['tag']} |")
    return head + "\n".join(L) + "\n\n" + tail


def retag(report: dict) -> dict:
    cells = report["cells"]
    return report | {
        "noise": "margins and standard errors are approximate; see "
                 "scripts/report_prior_sensitivity.py",
        "statements": tag_statements(cells),
        "response_signs": tag_signs(cells)}


def main() -> None:
    with open(rps.OUT_JSON) as f:
        report = retag(json.load(f))
    with open(rps.OUT_JSON, "w") as f:
        json.dump(report, f, indent=1)
        f.write("\n")
    with open(rps.OUT_MD, "w", encoding="utf-8") as f:
        f.write(markdown(report))
    print("wrote results/prior_sensitivity.json and .md")


if __name__ == "__main__":
    main()
