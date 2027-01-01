from datetime import UTC, datetime, timedelta

import pytest

from ad_funnel.datasets import DatasetSnapshot, ObservationWindow


def test_release_distinguishes_repeat_impressions_from_click_events(tmp_path):
    raw = tmp_path / "testing2nd"
    raw.mkdir()
    fields = ["0"] * 26
    fields[:3] = ["same-id", "20130613000000000", "1"]
    fields[20], fields[22], fields[24] = "150", "3358", "3"
    first = "\t".join(fields)
    fields[1], fields[24] = "20130613000001000", "0"
    second = "\t".join(fields)
    fields[3] = "another-user"
    third = "\t".join(fields)
    (raw / "test.txt").write_text("\n".join((first, first, second, third)), encoding="utf-8")
    snapshot = DatasetSnapshot.build("ipinyou", raw, tmp_path / "snapshots")
    window = ObservationWindow(start="2013-06-13T00:00:00+08:00", end="2013-06-14T00:00:00+08:00")
    result = snapshot.query(window, window, scope="3358", metrics=("impressions", "clicks", "cpc"))
    assert {row["metric"]: row["value"] for row in result["slices"]} == {
        "impressions": 3, "clicks": 1, "cpc": 0.45,
    }
    release = result["statistics"]["test_click_count_basis"]["current"]
    assert release["click_events"] == 3
    assert release["cpc"] == pytest.approx(0.15)


def test_ipinyou_reaggregates_weighted_metrics_and_checks_snapshot(ipinyou_snapshot):
    snapshot, current, baseline = ipinyou_snapshot
    result = snapshot.query(
        current,
        baseline,
        scope="3358",
        metrics=("ctr", "cvr", "cpc", "win_rate"),
        dimension="region",
        trace_limit=4,
    )
    totals = {
        (item["dimensions"]["window"], item["metric"]): item
        for item in result["slices"]
        if len(item["dimensions"]) == 1
    }
    assert totals["baseline", "ctr"]["value"] == pytest.approx(0.5)
    assert totals["current", "ctr"]["value"] == pytest.approx(0.25)
    assert totals["current", "cpc"]["value"] == pytest.approx(0.4)
    assert totals["current", "win_rate"]["value"] == pytest.approx(0.8)
    contributions = sum(
        row["within"] + row["structure"] + row["entered_or_left"]
        for row in result["decomposition"]
    )
    assert contributions == pytest.approx(-0.25)
    assert snapshot.manifest["coverage"]["events"]["duplicate_events"] == 3
    assert snapshot.manifest["coverage"]["events"]["unmatched_conversion"] == 1
    assert len(result["traces"]) == 4
    last = next(iter(snapshot.manifest["partitions"]))
    with (snapshot.path / last).open("ab") as stream:
        stream.write(b"corruption")
    with pytest.raises(ValueError, match="integrity check"):
        DatasetSnapshot(snapshot.path)


def test_zero_denominator_and_empty_windows_are_unavailable(ipinyou_snapshot):
    snapshot, current, _ = ipinyou_snapshot
    start = datetime(2013, 6, 1, tzinfo=UTC)
    empty = ObservationWindow(start=start, end=start + timedelta(hours=1))
    result = snapshot.query(
        current, empty, scope="3358", metrics=("ctr", "cvr"), dimension="region"
    )
    assert any(
        row["reason"] == "zero_denominator"
        and row["value"] is None
        and row["denominator"] == 0
        for row in result["slices"]
    )
    assert any(
        row["reason"] == "no_covered_observations" and row["value"] is None
        for row in result["slices"]
    )


def test_recflow_counts_stage_samples_and_separate_exposure_feedback(recflow_snapshot):
    snapshot, current, baseline = recflow_snapshot
    result = snapshot.query(
        current,
        baseline,
        scope=None,
        metrics=("coarse_neg", "rerank_neg", "realshow", "effective_view_rate", "pass_rate"),
        trace_limit=4,
    )
    current_values = {
        item["metric"]: item["value"]
        for item in result["slices"]
        if item["dimensions"]["window"] == "current"
    }
    assert current_values == {
        "coarse_neg": 3,
        "rerank_neg": 1,
        "realshow": 2,
        "effective_view_rate": 0.5,
        "pass_rate": None,
    }
    assert result["basis"] == "stage_sample_counts_and_real_exposure_feedback"
    rows = {
        item["metric"]: item
        for item in result["slices"]
        if item["dimensions"]["window"] == "current"
    }
    assert rows["effective_view_rate"]["numerator"] == 1
    assert rows["effective_view_rate"]["denominator"] == 2
    assert rows["coarse_neg"]["unit"] == "sampled_candidate"
    assert result["trace_coverage"] == {
        "window": "current",
        "kind": "sample",
        "returned": 1,
        "limit": 4,
    }
    assert len(result["traces"]) == 1
    assert len(result["traces"][0]["candidates"]) == 5
