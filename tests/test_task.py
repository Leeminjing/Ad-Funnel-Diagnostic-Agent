from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from pydantic import ValidationError

from ad_funnel.agents.orchestrator import AnalysisPlan, Assessment, Orchestrator
from ad_funnel.artifacts.task import (
    AdStage,
    Evidence,
    ExperimentDesign,
    Report,
    Source,
    Status,
    Task,
    TaskRequest,
)


def test_task_progresses_through_analysis_before_archiving():
    task = Task(
        task_id=uuid4(),
        caller="caller",
        request=TaskRequest(
            source=Source.ALERT, objective="Investigate CTR", scope=("campaign-1",)
        ),
    )
    with pytest.raises(ValueError):
        task.advance(Status.ARCHIVED)
    assert task.advance(Status.ANALYZING).advance(Status.ARCHIVED).status == Status.ARCHIVED


def test_experiment_requires_distinct_control_and_treatment():
    with pytest.raises(ValidationError):
        ExperimentDesign(
            hypothesis="CTR rises",
            buckets=("control", "control"),
            core_metrics=("ctr",),
            guardrail_metrics=("latency",),
            stop_conditions=("planned_duration",),
        )


def test_structured_diagnosis_requires_ordered_unique_causes_and_support():
    old = Report(attribution=(), evidence_strength="moderate", recommendations=(), missing_data=())
    assert old.diagnosis is None
    finding = {
        "cause_code": "bidding", "stage": "bidding", "rank": 1, "finding": "Lower win rate",
        "evidence_ids": ["current-win"], "evidence_strength": "moderate",
    }
    value = {**old.model_dump(), "diagnosis": [finding]}
    assert Report.model_validate(value).diagnosis[0].cause_code == "bidding"
    for invalid in (
        {"diagnosis": [{**finding, "rank": 2}]},
        {"diagnosis": [{**finding, "evidence_ids": []}]},
        {"diagnosis": [finding, {**finding, "rank": 2}]},
        {"evidence_strength": "insufficient"},
    ):
        with pytest.raises(ValidationError):
            Report.model_validate({**value, **invalid})


@pytest.mark.parametrize(
    "cause,metric,expected",
    [
        ("traffic_mix", "impressions", ("traffic_mix",)),
        ("bidding", "win_rate", ()),
        ("automation", "impressions", ()),
    ],
)
async def test_assessment_preserves_verified_facts_and_limits_attribution(
    cause, metric, expected
):
    task = Task(
        task_id=uuid4(),
        caller="test",
        request=TaskRequest(
            source=Source.QUESTION,
            objective="Compare windows",
            scope=("campaign",),
        ),
    )
    plan = AnalysisPlan(
        start="2027-01-01T00:00:00Z",
        end="2027-01-02T00:00:00Z",
        metrics=(metric,),
        comparison="Previous day",
        stages=(AdStage.TRAFFIC_STRATEGY,),
    )
    observation = {"metric": metric, "dimensions": {"window": "current"}, "value": 4.0}
    evidence = (
        Evidence(
            stage=AdStage.TRAFFIC_STRATEGY,
            evidence_id="now",
            metric_slices=({**observation, "evidence_id": "now"},),
            gaps=("model_version",),
        ),
    )
    model = AsyncMock()
    model.ask.return_value = Assessment.model_validate(
        {
            "branch": "recommendation",
            "attribution": ["A measured change exists"],
            "evidence_strength": "weak",
            "recommendations": ["Review allocation"],
            "gaps": [],
            "diagnosis": [
                {
                    "cause_code": cause,
                    "stage": "traffic_strategy",
                    "rank": 1,
                    "finding": "Candidate",
                    "evidence_ids": ["now"],
                    "evidence_strength": "weak",
                    "observations": [{**observation, "evidence_id": "now"}],
                }
            ],
        }
    )
    agent = Orchestrator(model, diagnosis_context={})
    assessment = await agent.assess(task, plan, evidence, None)
    model.ask.side_effect = AssertionError(
        "Report generation must use the existing assessment"
    )
    report = await agent.report(task, assessment, evidence, None, None)
    assert tuple(item.cause_code for item in report.diagnosis) == expected
    assert report.evidence_strength == ("weak" if expected else "insufficient")
    assert report.attribution == ("A measured change exists",)
    assert report.observed_metrics == {f"current.{metric}": 4.0}
    assert not expected or "model_version" not in report.missing_data
    model.ask.assert_awaited_once()
