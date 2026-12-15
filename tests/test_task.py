from uuid import uuid4

import pytest
from pydantic import ValidationError

from ad_funnel.artifacts.task import ExperimentDesign, Source, Status, Task, TaskRequest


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
