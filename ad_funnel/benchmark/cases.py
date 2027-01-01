import json
import random
from collections import Counter
from datetime import UTC, datetime, timedelta, timezone
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from pydantic import Field, JsonValue

from ..agents.orchestrator import AnalysisPlan, DiagnosisContext
from ..artifacts.task import AdStage, Payload, Text
from ..datasets import DatasetSnapshot, ObservationWindow
from ..datasets.adapters import ObservationQuery
from ..datasets.ipinyou import ADVERTISERS
from ..datasets.snapshot import _fingerprint
from .injection import FaultInjector, Intervention
from .scenarios import Kind, Scenario, ScenarioSet

_IPY_METRICS = (
    "impressions",
    "clicks",
    "conversions",
    "ctr",
    "cvr",
    "win_rate",
    "cpc",
    "cpa",
)
_REC_METRICS = ("candidate_samples", "coarse_neg", "rank_pos", "rerank_pos", "realshow")
_HISTORICAL_REPORTS = {
    "IPY-3358-001": ("Conversion cost", ("ctr", "cvr", "cpc", "cpa")),
    "IPY-002": ("Click-through rate", ("ctr",)),
    "IPY-003": ("Auction win rate", ("win_rate",)),
    "IPY-004": ("Traffic structure", ("ctr",)),
    "REC-010": ("Recommendation-stage observations", ("coarse_neg", "rank_pos", "realshow")),
}
_EXPECTED = {
    "candidate_coverage": "candidate_samples",
    "coarse_ranking": "coarse_neg",
    "fine_ranking": "rank_pos",
    "reranking": "rerank_pos",
    "traffic_mix": "impressions",
    "bidding": "win_rate",
    "customer_policy": "impressions",
    "automation": "impressions",
    "click_loss": "clicks",
    "conversion_delay": "conversions",
}
_STAGES = {
    "ipinyou": (
        AdStage.BIDDING,
        AdStage.TRAFFIC_STRATEGY,
        AdStage.CUSTOMER_STRATEGY,
        AdStage.AUTOMATION,
    ),
    "recflow": (
        AdStage.RECALL,
        AdStage.COARSE_RANKING,
        AdStage.FINE_RANKING,
        AdStage.MIXED_RANKING,
    ),
}


class CaseInput(Payload):
    case_id: Text
    dataset: Text
    snapshot: Text
    objective: Text
    scope: Text | None
    current: ObservationWindow
    baseline: ObservationWindow
    metrics: tuple[Text, ...]
    dimension: Text
    initial_summary: dict[str, JsonValue]


class CaseAnswer(Payload):
    case_id: Text
    kind: Kind
    source_snapshot: Text
    causes: tuple[Text, ...] = ()
    interventions: tuple[dict[str, JsonValue], ...] = ()
    metrics: dict[Text, float]
    expected_evidence: dict[Text, Text]
    direction: dict[Text, Text] = Field(default_factory=dict)
    missing: tuple[Text, ...] = ()


@lru_cache(maxsize=1)
def _auction_coverage(snapshot):
    # A narrow scan lets us skip empty hours and incomplete auction windows
    # without reading every dimension and constructing a replay for each try.
    times = ObservationWindow(
        start=datetime.fromisoformat(snapshot.manifest["first_observation"]),
        end=datetime.fromisoformat(snapshot.manifest["last_observation"]) + timedelta(microseconds=1),
    )
    columns = ["timestamp", "advertiser", "bid", "impression", "click", "conversion", "test"]
    chunks = []
    for rows in snapshot._frames(times, columns=columns):
        rows["incomplete"] = rows["test"] | (rows["impression"] & ~rows["bid"])
        keys = ["advertiser", rows["timestamp"].dt.floor("5min")]
        chunks.append(rows.groupby(keys)[["impression", "click", "conversion", "incomplete"]].sum())
    counts = pd.concat(chunks).groupby(level=[0, 1]).sum().reset_index()
    hours = counts.groupby(["advertiser", counts["timestamp"].dt.floor("h")]).sum(numeric_only=True)
    return counts.set_index(["advertiser", "timestamp"]), hours


class BenchmarkCase:
    @classmethod
    def build(
        cls, case: Scenario, snapshot: DatasetSnapshot, snapshots: Path, reserved: list
    ):
        used = 0
        for scope, current, baseline, dimension in cls._windows(case, snapshot):
            if any(
                other_dataset == case.dataset
                and (scope == other_scope or None in (scope, other_scope))
                and left.start < right.end
                and right.start < left.end
                for other_dataset, other_scope, other_windows in reserved
                for left in (current, baseline)
                for right in other_windows
            ):
                continue
            used += 1
            metrics = _IPY_METRICS if case.dataset == "ipinyou" else _REC_METRICS
            options = {"scope": scope, "metrics": metrics, "dimension": dimension}
            original = snapshot.query(current, baseline, **options)
            values = cls._totals(original)
            if case.id in _HISTORICAL_REPORTS:
                focus, required = _HISTORICAL_REPORTS[case.id]
                if any(f"{label}.{metric}" not in values
                       for label in ("current", "baseline") for metric in required):
                    continue
                if focus == "Traffic structure" and not any(
                    abs(group["structure"] + group["entered_or_left"]) > 0
                    for group in original["decomposition"]
                ):
                    continue
            primary = (
                "impressions" if case.dataset == "ipinyou" else "candidate_samples"
            )
            if (
                min(
                    values.get(f"current.{primary}", 0),
                    values.get(f"baseline.{primary}", 0),
                )
                < 2
            ):
                continue
            original_values = cls._independent(
                snapshot, current, baseline, scope, values
            )
            if case.kind == "normal":
                normal_metric = (
                    "ctr" if case.dataset == "ipinyou" else "candidate_samples"
                )
                now, then = (
                    values.get(f"{window}.{normal_metric}")
                    for window in ("current", "baseline")
                )
                if (
                    now is None
                    or then is None
                    or abs(now - then) > max(abs(then) * 0.25, 0.0001)
                ):
                    continue
            rules = tuple(
                Intervention(name, case.seed + i)
                for i, name in enumerate(case.interventions)
            )
            observed, selected = original, snapshot
            if rules:
                try:
                    selected = FaultInjector().inject(
                        snapshot, current, baseline, scope, rules, snapshots
                    )
                except ValueError:
                    continue
                observed = selected.query(current, baseline, **options)
            totals = cls._totals(observed)
            if "evidence_missing" in case.interventions and totals:
                raise ValueError("Evidence withholding did not hide the fixed metrics")
            if any(
                name not in totals
                or name not in original_values
                or totals[name] >= original_values[name]
                for rule in rules
                if rule.code in _EXPECTED
                for name in (f"current.{_EXPECTED[rule.code]}",)
            ):
                continue
            if case.id.startswith("B-") and case.kind in {"single", "multiple"}:
                identifiable = True
                for rule in rules:
                    metric = _EXPECTED[rule.code]
                    current_key, baseline_key = (
                        f"current.{metric}",
                        f"baseline.{metric}",
                    )
                    if (
                        baseline_key not in totals
                        or totals[current_key] >= totals[baseline_key]
                    ):
                        identifiable = False
                        break
                    remaining = tuple(other for other in rules if other != rule)
                    if remaining:
                        try:
                            without = FaultInjector().inject(
                                snapshot, current, baseline, scope, remaining, snapshots
                            )
                            unaffected = cls._totals(
                                without.query(current, baseline, **options)
                            )
                        except ValueError:
                            identifiable = False
                            break
                        if (
                            unaffected.get(current_key, totals[current_key])
                            <= totals[current_key]
                        ):
                            identifiable = False
                            break
                if not identifiable:
                    continue
            independent = cls._independent(selected, current, baseline, scope, totals)
            objective = (
                "Compare CTR, CVR and acquisition cost for advertiser 3358 across the released windows. "
                "Explain the relation between click cost and conversion cost and the limits of attribution."
                if case.window
                else (
                    "Compare the two windows for the scoped campaign. Check traffic mix, "
                    "auction outcomes and ad performance using verified observations."
                    if case.dataset == "ipinyou"
                    else "Compare observed candidate-stage and exposure data across windows. "
                    "Localize changes and distinguish sampled records from total funnel activity."
                )
            )
            if case.id in _HISTORICAL_REPORTS:
                objective += f" Focus on {_HISTORICAL_REPORTS[case.id][0].lower()}."
            summary = {
                "basis": observed["basis"],
                "windows": observed["windows"],
                "snapshot": selected.version,
                "statistics": observed["statistics"],
                "gaps": observed["gaps"]
                + (
                    ["link_traces_unavailable"]
                    if "link_traces" in selected.manifest["coverage"].get("masked", ())
                    else []
                ),
                "totals": {
                    key: {
                        "value": value,
                        "evidence_id": _fingerprint([case.id, selected.version, key]),
                    }
                    for key, value in totals.items()
                },
            }
            visible = CaseInput(
                case_id=case.id,
                dataset=case.dataset,
                snapshot=selected.version,
                objective=objective,
                scope=scope,
                current=current,
                baseline=baseline,
                metrics=metrics,
                dimension=dimension,
                initial_summary=summary,
            )
            expected = {
                rule.code: _EXPECTED[rule.code]
                for rule in rules
                if rule.code in _EXPECTED
            }
            answer = CaseAnswer(
                case_id=case.id,
                kind=case.kind,
                source_snapshot=snapshot.version,
                causes=tuple(expected),
                metrics=independent,
                expected_evidence=expected,
                direction={
                    key.removeprefix("current."): (
                        "up"
                        if value
                        > independent[f"baseline.{key.removeprefix('current.')}"]
                        else "down"
                    )
                    for key, value in independent.items()
                    if key.startswith("current.")
                    and f"baseline.{key.removeprefix('current.')}" in independent
                    and value != independent[f"baseline.{key.removeprefix('current.')}"]
                },
                interventions=tuple(
                    {"code": rule.code, "seed": rule.seed, "fraction": rule.fraction}
                    for rule in rules
                ),
                missing=("metric_unavailable", "link_traces_unavailable")
                if "evidence_missing" in case.interventions
                else ("policy_decision",)
                if "indistinguishable_policy" in case.interventions
                else (),
            )
            reserved.append((case.dataset, scope, (current, baseline)))
            return visible, answer
        raise ValueError(
            f"{case.id}: no eligible isolated observation pair after {used} candidates"
        )

    @staticmethod
    def _totals(observed):
        return {
            f"{record['dimensions']['window']}.{record['metric']}": record["value"]
            for record in observed["slices"]
            if len(record["dimensions"]) == 1 and record["value"] is not None
        }

    @staticmethod
    def _independent(snapshot, current, baseline, scope, expected):
        if not expected:
            return {}
        computed = {}
        for label, window in (("current", current), ("baseline", baseline)):
            counts = Counter()
            for frame in snapshot._frames(window, scope):
                if snapshot.manifest["dataset"] == "recflow":
                    counts.update(
                        candidate_samples=int(frame["observed_candidate"].sum())
                    )
                    for metric in _REC_METRICS[1:-1]:
                        counts[metric] += int(
                            frame.loc[frame["observed_candidate"], metric].sum()
                        )
                    counts["realshow"] += int(frame["exposure_source"].sum())
                else:
                    visible = frame["conversion_visible_at"] < window.end
                    counts.update(
                        impressions=int(frame["impression"].sum()),
                        clicks=int(frame["click"].sum()),
                        conversions=int((frame["conversion"] & visible).sum()),
                        bids=int(frame["bid"].sum()),
                        cost=int(frame["paying_price"].sum()),
                    )
            for key in expected:
                if not key.startswith(f"{label}."):
                    continue
                metric = key.split(".", 1)[1]
                formulas = {
                    "ctr": ("clicks", "impressions", 1),
                    "cvr": ("conversions", "clicks", 1),
                    "win_rate": ("impressions", "bids", 1),
                    "cpc": ("cost", "clicks", 1000),
                    "cpa": ("cost", "conversions", 1000),
                }
                if metric in formulas:
                    num, denom, unit = formulas[metric]
                    value = counts[num] / (counts[denom] * unit)
                else:
                    value = counts[metric]
                if abs(value - expected[key]) > max(1, abs(value)) * 1e-10:
                    raise ValueError(f"Independent reconciliation failed for {key}")
                computed[key] = value
        return computed

    @staticmethod
    def _windows(case, snapshot):
        utc8 = UTC if case.dataset == "recflow" else timezone(timedelta(hours=8))
        if case.window:
            start = datetime(2013, 6, 6, tzinfo=utc8)
            cut = datetime(2013, 6, 13, tzinfo=utc8)
            end = datetime(2013, 6, 16, tzinfo=utc8)
            yield (
                "3358",
                ObservationWindow(start=cut, end=end),
                ObservationWindow(start=start, end=cut),
                "region",
            )
            return
        generator = random.Random(case.seed)
        if case.dataset == "ipinyou":
            bidding = "bidding" in case.interventions or case.id == "IPY-003"
            short, hours = _auction_coverage(snapshot)
            use_short_windows = bidding or case.id.startswith("B-")
            width = timedelta(minutes=5) if use_short_windows else timedelta(hours=1)
            counts = short if use_short_windows else hours
            valid = counts["impression"] >= 2
            if bidding or case.id.startswith("B-"):
                valid &= counts["incomplete"] == 0
            previous = set(counts.index[valid])
            for code, column in (("click_loss", "click"), ("conversion_delay", "conversion")):
                if code in case.interventions:
                    valid &= counts[column] > 0
            options = [
                (scope, stamp.to_pydatetime())
                for scope, stamp in counts.index[valid]
                if scope != "3358" and (scope, stamp - width) in previous
            ]
            generator.shuffle(options)
            for scope, midpoint in options[:160]:
                yield (
                    scope,
                    ObservationWindow(start=midpoint, end=midpoint + width),
                    ObservationWindow(start=midpoint - width, end=midpoint),
                    "region",
                )
            return
        dates = tuple(
            datetime.fromisoformat(day).replace(tzinfo=UTC)
            for day in snapshot.manifest["dates"]
        )
        width = timedelta(seconds=15)
        count = timedelta(days=1) // width - 2
        attempts = 0
        while attempts < 160:
            attempts += 1
            midpoint = generator.choice(dates) + width * generator.randint(1, count)
            baseline = ObservationWindow(start=midpoint - width, end=midpoint)
            current = ObservationWindow(start=midpoint, end=midpoint + width)
            yield None, current, baseline, "category"

    @staticmethod
    def _runtime(case: CaseInput, snapshot: DatasetSnapshot):
        plan = AnalysisPlan(
            start=case.current.start,
            end=case.current.end,
            metrics=case.metrics,
            comparison=f"{case.baseline.start.isoformat()} to {case.baseline.end.isoformat()}",
            stages=_STAGES[case.dataset],
        )
        return (
            DiagnosisContext(plan=plan, initial_summary=case.initial_summary),
            ObservationQuery(
                snapshot,
                case.current,
                case.baseline,
                case.scope,
                case.metrics,
                case.dimension,
            ),
        )


def _json(path: Path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True), encoding="utf-8"
    )


def _prepare(workspace: Path, spec: ScenarioSet) -> Path:
    snapshots = workspace / "snapshots"
    sources = {
        name: DatasetSnapshot.build(name, workspace / "raw" / name, snapshots)
        for name in ("ipinyou", "recflow")
    }
    absent = set(ADVERTISERS) - set(sources["ipinyou"].manifest["coverage"]["advertisers"])
    if absent:
        raise ValueError(f"Formal preparation requires all nine iPinYou advertisers; missing {sorted(absent)}")
    version = _fingerprint(
        [
            spec.model_dump(mode="json"),
            *(snapshot.version for snapshot in sources.values()),
        ]
    )
    prepared = workspace / "prepared"
    prepared.mkdir(parents=True, exist_ok=True)
    target = prepared / version
    if not target.exists():
        with TemporaryDirectory(prefix=".prepare-", dir=prepared) as staging:
            stage = Path(staging)
            visible = stage / "inputs"
            private = stage / "answers"
            visible.mkdir()
            private.mkdir()
            reserved = []
            if spec.version != "industrial-v2":
                for existing in sorted(prepared.glob("*/inputs/*.json")):
                    previous = CaseInput.model_validate_json(existing.read_bytes())
                    reserved.append(
                        (
                            previous.dataset,
                            previous.scope,
                            (previous.current, previous.baseline),
                        )
                    )
            for scenario in spec.cases:
                case, answer = BenchmarkCase.build(
                    scenario, sources[scenario.dataset], snapshots, reserved
                )
                _json(visible / f"{case.case_id}.json", case.model_dump(mode="json"))
                _json(private / f"{case.case_id}.json", answer.model_dump(mode="json"))
            inputs = sha256()
            for case in spec.cases:
                inputs.update(
                    sha256((visible / f"{case.id}.json").read_bytes()).digest()
                )
            _json(
                stage / "manifest.json",
                {
                    "version": version,
                    "scenario_version": spec.version,
                    "case_ids": [case.id for case in spec.cases],
                    "inputs_sha256": inputs.hexdigest(),
                    "source_snapshots": {
                        name: item.version for name, item in sources.items()
                    },
                },
            )
            try:
                stage.rename(target)
            except OSError:
                if not target.is_dir():
                    raise
    from .reporting import _write_json

    _write_json(prepared / "current.json", {"version": version})
    return target
