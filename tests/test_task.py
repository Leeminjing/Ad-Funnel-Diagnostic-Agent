from uuid import uuid4

import pytest
from pydantic import ValidationError

from ad_funnel.artifacts.task import (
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
