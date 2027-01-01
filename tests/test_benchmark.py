import json
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from ad_funnel.benchmark.cases import BenchmarkCase, CaseAnswer
from ad_funnel.benchmark.runner import BenchmarkRunner
from ad_funnel.benchmark.scenarios import _read_scenarios
from ad_funnel.benchmark.scoring import score_predictions


def test_formal_scenario_spec_has_all_strata():
    scenarios = _read_scenarios(Path("benchmarks/scenarios.yaml"))
    assert len(scenarios.cases) == 100
    assert scenarios.cases[0].id == "IPY-3358-001"


def test_auction_history_requires_two_complete_adjacent_windows(ipinyou_snapshot, tmp_path):
    import pandas as pd

    snapshot, current, _ = ipinyou_snapshot
    sample = pd.concat(snapshot._frames(current, "3358"), ignore_index=True)
    times = [current.start + timedelta(minutes=n) for n in (0, 5, 10)]
    frames = [
        sample.assign(timestamp=stamp, advertiser="1458", bid=index != 2)
        for index, stamp in enumerate(times)
    ]
    source = snapshot._derive(tmp_path / "snapshots", frames)
    scenario = next(
        item for item in _read_scenarios(Path("benchmarks/scenarios.yaml")).cases
        if item.id == "IPY-003"
    )
    case, answer = BenchmarkCase.build(scenario, source, tmp_path / "snapshots", [])
    assert case.baseline.start == times[0]
    assert case.current.start == case.baseline.end == times[1]
    assert case.current.end == times[2]
    assert answer.metrics["current.win_rate"] == pytest.approx(0.8)


def test_partial_multi_cause_and_failed_insufficient_are_scored_separately():
    answer = CaseAnswer(
        case_id="multi",
        kind="multiple",
        source_snapshot="v",
        causes=("bidding", "click_loss"),
        metrics={"current.ctr": 0.1},
        expected_evidence={"bidding": "win_rate", "click_loss": "clicks"},
    )
    insufficient = CaseAnswer(
        case_id="insufficient",
        kind="insufficient",
        source_snapshot="v",
        metrics={},
        expected_evidence={},
        missing=("metric_unavailable",),
    )
    keys = [
        {"case_id": item, "group": "C", "repeat": 1}
        for item in ("multi", "insufficient", "missing")
    ]
    report = {
        "attribution": ["Bid pressure"],
        "evidence_strength": "weak",
        "recommendations": [],
        "missing_data": [],
        "observed_metrics": {"current.ctr": 0.1},
        "diagnosis": [
            {
                "rank": 1,
                "cause_code": "bidding",
                "stage": "bidding",
                "finding": "Bid pressure",
                "evidence_strength": "weak",
                "evidence_ids": ["citation"],
            },
        ],
    }
    predicted = [
        {**keys[0], "report": report, "evidence": {"citation": {"metric": "win_rate"}}},
        {**keys[1], "error": "model failed"},
    ]
    rows, totals = score_predictions(
        predicted,
        {"multi": answer, "insufficient": insufficient, "missing": insufficient},
        keys,
    )
    assert rows[0]["f1"] == pytest.approx(2 / 3)
    assert rows[0]["recall3"] == 0.5
    assert rows[1]["insufficient"] is False
    assert rows[2]["error"] == "missing_prediction"
    assert totals["C"]["task_success_rate"] == pytest.approx(1 / 3)


async def test_execution_resumes_without_reading_answers_or_redoing_finished_groups(
    tmp_path, monkeypatch
):
    runner = BenchmarkRunner(tmp_path)
    case = SimpleNamespace(case_id="c", snapshot="snap")
    prepared = tmp_path / "prepared" / "p"
    answers = prepared / "answers" / "c.json"
    answers.parent.mkdir(parents=True)
    answer = CaseAnswer(
        case_id="c",
        kind="normal",
        source_snapshot="snap",
        metrics={},
        expected_evidence={},
    )
    answers.write_text(answer.model_dump_json(), encoding="utf-8")
    manifest = {"version": "p", "scenario_version": "s", "source_snapshots": {}}
    state = SimpleNamespace(knowledge_version="k", retrieval={}, model=SimpleNamespace(model_id="trial"))
    original_read = Path.read_bytes

    def guarded_read(path):
        if path == answers and not list((tmp_path / "results").glob("*/predictions.jsonl")):
            pytest.fail("An answer was read before predictions were frozen")
        return original_read(path)

    monkeypatch.setattr(Path, "read_bytes", guarded_read)

    @asynccontextmanager
    async def stub_context(*unused):
        yield None

    app = SimpleNamespace(
        state=state, router=SimpleNamespace(lifespan_context=stub_context)
    )
    monkeypatch.setattr(
        runner, "_cases", lambda *args: (prepared, manifest, {"c": case})
    )
    monkeypatch.setattr(runner, "_app", lambda *args, **kwargs: app)
    monkeypatch.setattr(runner, "_client", stub_context)
    monkeypatch.setattr("ad_funnel.benchmark.runner._code_version", lambda: ("commit", "tree"))
    calls = []

    async def mock_execute(service, client, item, run_id, group, repeat):
        assert not (tmp_path / "results" / run_id / "predictions.jsonl").exists()
        if (
            (group, repeat) == ("B", 1)
            and calls.count(("A", 1)) == 1
            and len(calls) == 1
        ):
            calls.append(("interrupted", 1))
            raise RuntimeError("interrupted")
        calls.append((group, repeat))
        return {
            "case_id": item.case_id,
            "repeat": repeat,
            "group": group,
            "error": "test-failure",
        }

    monkeypatch.setattr(runner, "_execute", mock_execute)
    with pytest.raises(ExceptionGroup) as interrupted:
        await runner.run()
    assert interrupted.value.subgroup(RuntimeError) is not None
    state.model.model_id = "other"
    with pytest.raises(ValueError, match="recorded model"):
        await runner.run()
    state.model.model_id = "trial"
    result = await runner.run()
    assert json.loads((result / "manifest.json").read_text())["model"] == "trial"
    assert calls.count(("A", 1)) == 1
    assert all(calls.count((group, n)) == 1 for group in "ABCD" for n in range(1, 4))
    assert len((result / "predictions.jsonl").read_text().splitlines()) == 12
    initial = json.loads((result / "metrics.json").read_text())
    assert runner._score() == result
    assert json.loads((result / "metrics.json").read_text()) == initial
