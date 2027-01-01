import os
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from ad_funnel.benchmark.runner import BenchmarkRunner
from ad_funnel.datasets import DatasetSnapshot, ObservationWindow

_WORKSPACE = "AD_FUNNEL_REAL_DATA_WORKSPACE"


@pytest.fixture
def real_workspace():
    if not (root := os.getenv(_WORKSPACE)):
        pytest.skip(f"Set {_WORKSPACE} to an external workspace with official datasets")
    return Path(root)


@pytest.mark.real_data
def test_ipinyou_3358_reconciles_to_paper_from_raw_events(real_workspace):
    snapshot = DatasetSnapshot.build(
        "ipinyou", real_workspace / "raw" / "ipinyou", real_workspace / "snapshots"
    )
    train = ObservationWindow(
        start="2013-06-06T00:00:00+08:00", end="2013-06-13T00:00:00+08:00"
    )
    test = ObservationWindow(
        start="2013-06-13T00:00:00+08:00", end="2013-06-16T00:00:00+08:00"
    )
    result = snapshot.query(
        test,
        train,
        scope="3358",
        metrics=("impressions", "clicks", "conversions", "ctr", "cvr", "cpc", "cpa"),
    )
    values = {
        (item["dimensions"]["window"], item["metric"]): item["value"]
        for item in result["slices"]
    }
    for key, expected in {
        ("baseline", "impressions"): 1742104,
        ("baseline", "clicks"): 1358,
        ("baseline", "conversions"): 369,
        ("current", "impressions"): 300928,
        ("current", "clicks"): 260,
        ("current", "conversions"): 58,
    }.items():
        assert values[key] == expected, (
            f"Release snapshot {snapshot.version}, count {key}"
        )
    assert values["baseline", "cpc"] == pytest.approx(118.51, abs=0.02)
    # The release appends an event count. Table 3 sums it, whereas the
    # diagnostic rates count each clicked impression only once.
    paper = result["statistics"]["test_click_count_basis"]["current"]
    assert paper["click_events"] == 339
    assert paper["clicked_impressions"] == values["current", "clicks"]
    assert paper["cpc"] == pytest.approx(100.77, abs=0.02)
    assert paper["cvr"] == pytest.approx(58 / 339)
    assert values["current", "cpc"] == pytest.approx(34159.766 / 260)
    assert values["current", "cvr"] == pytest.approx(58 / 260)
    assert values["baseline", "cpa"] == pytest.approx(436.16, abs=0.02)
    assert values["current", "cpa"] == pytest.approx(588.95, abs=0.02)


@pytest.mark.real_data
def test_recflow_release_yields_observed_samples_and_exposures(real_workspace):
    snapshot = DatasetSnapshot.build(
        "recflow", real_workspace / "raw" / "recflow", real_workspace / "snapshots"
    )
    start = datetime.fromisoformat(snapshot.manifest["first_observation"])
    midpoint = start + timedelta(minutes=2)
    result = snapshot.query(
        ObservationWindow(start=midpoint, end=midpoint + timedelta(minutes=2)),
        ObservationWindow(start=start, end=midpoint),
        scope=None,
        metrics=("realshow", "coarse_neg", "pass_rate"),
    )
    assert any(
        row["value"] and row["metric"] == "coarse_neg" for row in result["slices"]
    )
    assert any(row["value"] and row["metric"] == "realshow" for row in result["slices"])
    assert all(
        row["value"] is None for row in result["slices"] if row["metric"] == "pass_rate"
    )


@pytest.mark.benchmark
async def test_formal_benchmark_runs_1200_executions(real_workspace):
    result = await BenchmarkRunner(real_workspace).run()
    assert (
        len((result / "predictions.jsonl").read_text(encoding="utf-8").splitlines())
        == 1200
    )
    assert (result / "metrics.json").is_file()
