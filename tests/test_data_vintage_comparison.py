"""results/data_vintage_comparison.* and the script that writes them."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def mod():
    path = REPO / "scripts" / "compare_data_vintages.py"
    spec = importlib.util.spec_from_file_location("compare_data_vintages", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_the_table_follows_from_the_json(mod):
    r = json.loads((REPO / "results" / "data_vintage_comparison.json").read_text())
    md = (REPO / "results" / "data_vintage_comparison.md").read_text()
    assert md == mod.markdown(r)
    assert r["seeds"] == 256
    assert all((REPO / f).exists() for f in r["files"].values())


def test_no_forecast_figure_is_clear_of_simulation_noise(mod):
    """What the documents say about the 24 December data change. The largest
    mean change in a median is 0.018pp, UK CPI in 2027Q3."""
    r = json.loads((REPO / "results" / "data_vintage_comparison.json").read_text())
    rows = [x for x in r["rows"] if x["section"].startswith("Forecast")]
    assert len(rows) == 65
    assert not any(x["clear_of_noise"] for x in rows)
    largest = max(abs(x["change"]) for x in rows if "median" in x["name"])
    assert largest == pytest.approx(0.018, abs=0.001)


def test_assemble_pairs_the_seeds(mod, tmp_path):
    rng = np.random.default_rng(0)
    old = rng.normal(10, 1, 40)
    new = old + 0.5 + rng.normal(0, 0.1, 40)
    parts = []
    for k in range(2):
        p = tmp_path / f"{k}.json"
        p.write_text(json.dumps({"rows": [
            {"seed": s, "old": {"1|x": old[s]}, "new": {"1|x": new[s]}}
            for s in range(20 * k, 20 * k + 20)]}))
        parts.append(str(p))
    row, = mod.assemble(parts)["rows"]
    d = new - old
    assert row["seeds"] == 40
    assert row["change"] == pytest.approx(d.mean(), abs=1e-5)
    assert row["se"] == pytest.approx(d.std(ddof=1) / np.sqrt(40), abs=1e-5)
    assert row["clear_of_noise"]
    with pytest.raises(SystemExit, match="twice"):
        mod.assemble([parts[0], parts[0]])
