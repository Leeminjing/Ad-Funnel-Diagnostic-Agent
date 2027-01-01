from collections import Counter
from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field

from ..artifacts.task import Payload, Text

Kind = Literal["history", "single", "multiple", "normal", "insufficient"]


class Scenario(Payload):
    id: str = Field(pattern=r"^(?:(?:IPY|REC)-[0-9-]+|B-[0-9a-f]{16})$")
    kind: Kind
    dataset: Literal["ipinyou", "recflow"]
    seed: int = Field(ge=0)
    window: Literal["paper_3358"] | None = None
    interventions: tuple[Text, ...] = ()


class ScenarioSet(Payload):
    version: Text
    cases: tuple[Scenario, ...]


def _read_scenarios(path: Path) -> ScenarioSet:
    spec = ScenarioSet.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    by_kind = Counter(case.kind for case in spec.cases)
    required = {
        "history": 20,
        "single": 40,
        "multiple": 15,
        "normal": 15,
        "insufficient": 10,
    }
    if not spec.cases or len({case.id for case in spec.cases}) != len(spec.cases):
        raise ValueError("Case identities must be unique in a nonempty specification")
    legacy = spec.version == "industrial-v2"
    if legacy and by_kind != required:
        raise ValueError(
            "The formal scenario set must have 100 unique cases in the declared strata"
        )
    for case in spec.cases:
        if case.id.startswith("B-") == legacy or (not legacy and case.window):
            raise ValueError(
                "Blind cases require opaque IDs and balanced source windows"
            )
        sizes = {
            "history": 0,
            "normal": 0,
            "single": 1,
            "multiple": 2,
            "insufficient": 1,
        }
        if (
            len(set(case.interventions)) != sizes[case.kind]
            or len(case.interventions) != sizes[case.kind]
        ):
            raise ValueError(f"{case.id} has incompatible interventions")
        unavailable = {"evidence_missing", "indistinguishable_policy"}
        if bool(unavailable.intersection(case.interventions)) != (
            case.kind == "insufficient"
        ):
            raise ValueError(f"{case.id} would mix insufficiency and cause labels")
        if not legacy and {
            "customer_policy",
            "automation",
            "conversion_delay",
        }.intersection(case.interventions):
            raise ValueError(
                f"{case.id} requires distinguishable policy or mature conversion observations"
            )
        if "indistinguishable_policy" in case.interventions and (
            legacy or case.dataset != "ipinyou"
        ):
            raise ValueError(
                f"{case.id} cannot represent an indistinguishable policy case"
            )
    return spec
