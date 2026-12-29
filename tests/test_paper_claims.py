"""The reading of the paper's Figure 4 and the check of the forecast rule."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
CSV = REPO / "data" / "external" / "brignone_piffer_2025_fig4_fevd_shares.csv"
RESULT = REPO / "results" / "paper_claims.json"
sys.path.insert(0, str(REPO / "scripts"))


@pytest.fixture(scope="module")
def shares():
    with open(CSV) as f:
        return {(r["variable"], r["colour"], int(r["horizon"])):
                float(r["share"]) for r in csv.DictReader(f)}


def test_the_figure_is_read_whole(shares):
    assert len(shares) == 8 * 6 * 21
    assert min(shares.values()) >= 0
    for v in {k[0] for k in shares}:
        for h in range(21):
            total = sum(s for k, s in shares.items() if k[0] == v and k[2] == h)
            assert total <= 1.001


@pytest.mark.parametrize("variable", ["world_gdp", "world_cpi", "oil_price"])
def test_blue_cannot_be_a_uk_shock(shares, variable):
    """UK shocks have no effect on world variables on impact, by the paper's
    own restriction. Blue does; green and red do not."""
    assert shares[variable, "blue", 0] > 0.15
    assert shares[variable, "green", 0] == shares[variable, "red", 0] == 0
    first_four = sum(shares[variable, c, 0]
                     for c in ("cyan", "yellow", "orange", "blue"))
    assert first_four == pytest.approx(1, abs=0.005)


def test_world_supply_has_no_impact_on_cpi_energy(shares):
    """A second restriction of the paper, on a colour whose label is right."""
    assert shares["cpi_energy", "yellow", 0] == 0


def test_csv_is_what_the_script_reads_from_the_pdf():
    pytest.importorskip("pymupdf")
    import extract_paper_fevd_shares as mod
    with open(CSV) as f:
        assert [{k: str(v) for k, v in r.items()} for r in mod.extract()] \
            == list(csv.DictReader(f))


def test_committed_forecast_rule_result_is_reproduced():
    import check_paper_claims as mod
    committed = json.loads(RESULT.read_text())["forecast_rule"]
    fresh = mod.forecast_rule()
    assert fresh == committed
    assert fresh["forecast_with_no_error"]["passes"] < fresh["needed"]
    others = fresh["no_error_under_other_versions_of_the_test"]
    assert max(others.values()) < fresh["needed"]
    rolling = json.loads((REPO / "results" / "rolling_evaluation.json")
                         .read_text())["production_spec"]["horizons"]
    q = [v for r in rolling
         for v in r["dm_pvalue_vs_drift_by_variable_fdr_q"].values()]
    assert fresh["this_model"]["smallest_q"] == pytest.approx(
        np.nanmin(np.array(q, dtype=float)), abs=1e-4)


@pytest.mark.slow
def test_committed_label_result_is_reproduced():
    import check_paper_claims as mod
    committed = json.loads(RESULT.read_text())["figure_4"]
    fresh = mod.figure_labels()
    assert fresh["best_blue_green_red"] == committed["best_blue_green_red"]
    for k, v in committed["rms_gap_points"].items():
        assert fresh["rms_gap_points"][k] == pytest.approx(v, abs=0.3)
