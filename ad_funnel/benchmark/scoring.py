from collections import Counter
from math import isclose
from statistics import mean, stdev

import numpy as np

from ..artifacts.task import Report
from .cases import CaseAnswer


def score_predictions(
    predictions: list[dict], answers: dict[str, CaseAnswer], expected: list[dict]
):
    forecasts = {}
    for prediction in predictions:
        key = _key(prediction)
        if key in forecasts:
            raise ValueError(f"Duplicate prediction for {key}")
        forecasts[key] = prediction
    if set(forecasts) - {_key(item) for item in expected}:
        raise ValueError("Frozen predictions include unknown execution keys")
    results = []
    for item in expected:
        answer = answers[item["case_id"]]
        row = forecasts.get(_key(item))
        error = "missing_prediction" if row is None else row.get("error")
        report = None
        if error is None:
            try:
                report = Report.model_validate(row["report"])
            except (KeyError, ValueError):
                error = "invalid_report"
        result = {
            "case_id": answer.case_id,
            "kind": answer.kind,
            "group": item["group"],
            "repeat": item["repeat"],
            "success": report is not None,
            "error": error,
        }
        known = set(answer.causes)
        candidates = (
            [item.cause_code for item in report.diagnosis or ()] if report else []
        )
        hits = len(set(candidates) & known)
        result["top1"] = (
            bool(candidates and candidates[0] in known)
            if answer.kind == "single"
            else None
        )
        result["recall3"] = hits / len(known) if known else None
        result["f1"] = (
            2 * hits / (len(candidates) + len(known))
            if answer.kind == "multiple"
            else None
        )
        result["false_positive"] = (
            bool(candidates or report and report.attribution)
            if answer.kind == "normal" and report
            else None
        )
        if answer.kind == "insufficient":
            mentioned = (
                " ".join(report.missing_data).casefold().replace(" ", "_")
                if report
                else ""
            )
            result["insufficient"] = bool(
                report
                and report.evidence_strength == "insufficient"
                and not candidates
                and not report.attribution
                and all(gap in mentioned for gap in answer.missing)
            )
        else:
            result["insufficient"] = None
        evidence = row.get("evidence", {}) if row else {}
        evidence_hits = evidence_total = 0
        if report:
            for candidate in report.diagnosis or ():
                required = answer.expected_evidence.get(candidate.cause_code)
                for evidence_id in candidate.evidence_ids:
                    observed = evidence.get(evidence_id)
                    evidence_total += 1
                    evidence_hits += bool(
                        required
                        and observed
                        and observed.get("metric") == required
                        and candidate.cause_code in known
                    )
        if known and not evidence_total:
            evidence_total = 1
        observed_metrics = report.observed_metrics or {} if report else {}
        result.update(
            {
                "metric_hits": sum(
                    key in observed_metrics
                    and isclose(
                        observed_metrics[key], value, rel_tol=1e-6, abs_tol=1e-9
                    )
                    for key, value in answer.metrics.items()
                ),
                "metric_total": len(answer.metrics),
                "evidence_hits": evidence_hits,
                "evidence_total": evidence_total,
                "elapsed_seconds": row.get("elapsed_seconds") if row else None,
                "usage": row.get("usage", {}) if row else {},
                "tool_calls": row.get("tool_calls", {}) if row else {},
            }
        )
        results.append(result)
    groups = {
        name: _aggregate([item for item in results if item["group"] == name])
        for name in sorted({item["group"] for item in expected})
    }
    return results, groups


def _key(value):
    return value["case_id"], value["group"], value["repeat"]


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _aggregate(rows):
    count = len(rows)
    failures = Counter(row["error"] for row in rows if row["error"])
    durations = [
        row["elapsed_seconds"] for row in rows if row["elapsed_seconds"] is not None
    ]
    successes = sum(row["success"] for row in rows)
    model = Counter()
    tools = Counter()
    for row in rows:
        model.update(row["usage"])
        tools.update(row["tool_calls"])
    metrics = {
        key: _ratio(sum(row[key] for row in rows if row[key] is not None), denominator)
        for key, denominator in {
            "top1": sum(row["kind"] == "single" for row in rows),
            "recall3": sum(row["kind"] in {"single", "multiple"} for row in rows),
            "f1": sum(row["kind"] == "multiple" for row in rows),
            "false_positive": sum(row["kind"] == "normal" for row in rows),
            "insufficient": sum(row["kind"] == "insufficient" for row in rows),
        }.items()
    }
    # The failure count is published separately. A failed normal case cannot count as a correct
    # normal decision, even though it produced no false-positive prediction.
    normal_failures = sum(
        row["kind"] == "normal" and not row["success"] for row in rows
    )
    repeats = {}
    for repeat in sorted({row["repeat"] for row in rows}):
        batch = [row for row in rows if row["repeat"] == repeat]
        repeats[repeat] = {
            "success_rate": sum(row["success"] for row in batch) / len(batch),
            "top1": _ratio(
                sum(row["top1"] is True for row in batch),
                sum(row["kind"] == "single" for row in batch),
            ),
        }
    top1_by_case = {}
    for row in rows:
        if row["kind"] == "single":
            top1_by_case.setdefault(row["case_id"], []).append(row["top1"] is True)
    confidence = None
    if len(top1_by_case) > 1:
        values = np.array([mean(group) for group in top1_by_case.values()])
        rng = np.random.default_rng(0)
        indices = rng.integers(0, len(values), size=(2000, len(values)))
        confidence = np.percentile(values[indices].mean(axis=1), [2.5, 97.5]).tolist()
    return {
        **metrics,
        "task_success_rate": successes / count,
        "successes": successes,
        "failures": dict(failures),
        "normal_failures": normal_failures,
        "executions": count,
        "evidence_accuracy": _ratio(
            sum(row["evidence_hits"] for row in rows),
            sum(row["evidence_total"] for row in rows),
        ),
        "metric_accuracy": _ratio(
            sum(row["metric_hits"] for row in rows),
            sum(row["metric_total"] for row in rows),
        ),
        "latency": {
            "mean": mean(durations) if durations else None,
            "p50": float(np.percentile(durations, 50)) if durations else None,
            "p95": float(np.percentile(durations, 95)) if durations else None,
        },
        "usage": dict(model),
        "tool_calls": dict(tools),
        "repeats": repeats,
        "repeat_success_rate_sd": stdev(
            item["success_rate"] for item in repeats.values()
        )
        if len(repeats) > 1
        else None,
        "top1_cluster_bootstrap_95pct": confidence,
    }
