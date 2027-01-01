from collections import Counter, defaultdict
from datetime import datetime
from math import isclose
from statistics import mean, stdev

import numpy as np

from ..artifacts.task import Report
from .cases import CaseAnswer

_CAUSE_STAGES = {
    "candidate_coverage": "recall",
    "coarse_ranking": "coarse_ranking",
    "fine_ranking": "fine_ranking",
    "reranking": "mixed_ranking",
    "traffic_mix": "traffic_strategy",
    "bidding": "bidding",
    "customer_policy": "customer_strategy",
    "automation": "automation",
}


def score_predictions(
    predictions: list[dict],
    answers: dict[str, CaseAnswer],
    expected: list[dict],
    *,
    enhanced: bool = False,
):
    forecasts = {}
    for prediction in predictions:
        key = _key(prediction)
        if key in forecasts:
            raise ValueError(f"Duplicate prediction for {key}")
        forecasts[key] = prediction
    if set(forecasts) - {_key(item) for item in expected}:
        raise ValueError("Frozen predictions include unknown execution keys")
    if len({_key(item) for item in expected}) != len(expected):
        raise ValueError("The experiment schedule contains duplicate executions")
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
                and (enhanced or not report.attribution)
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
        if enhanced:
            result.update(_evidence_quality(row, report, answer, result))
        results.append(result)
    groups = {
        name: _aggregate([item for item in results if item["group"] == name])
        for name in sorted({item["group"] for item in expected})
    }
    return results, groups


def _evidence_quality(row, report, answer, result):
    row = row or {}
    query = row.get("query", {})
    evidence = row.get("evidence", {})
    candidates = report.diagnosis or () if report else ()
    task_id = row.get("task_id")
    valid = verified = unverifiable = supported = 0
    supported_top1 = False
    for candidate in candidates:
        metric = answer.expected_evidence.get(candidate.cause_code)
        records = []
        for identifier in dict.fromkeys(
            (*candidate.evidence_ids, *candidate.counterevidence_ids)
        ):
            item = evidence.get(identifier)
            if not item:
                continue
            valid += 1
            if not task_id or item.get("task_id") != task_id or "value" not in item:
                unverifiable += 1
                continue
            dimensions = item.get("dimensions") or {}
            window = dimensions.get("window")
            if window not in ("current", "baseline") or set(dimensions) != {"window"}:
                continue
            if item.get("window_bounds") != query.get(window):
                continue
            expected = answer.metrics.get(f"{window}.{item.get('metric')}")
            if (
                expected is None
                or item["value"] is None
                or not isclose(item["value"], expected, rel_tol=1e-6, abs_tol=1e-9)
            ):
                continue
            stated = [
                value
                for value in candidate.observations
                if value.evidence_id == identifier
            ]
            if stated and any(
                value.metric != item["metric"]
                or value.dimensions != dimensions
                or value.value != item["value"]
                for value in stated
            ):
                continue
            verified += 1
            if identifier in candidate.evidence_ids and item["metric"] == metric:
                records.append((window, item["value"]))
        previous = answer.metrics.get(f"baseline.{metric}")
        direction = answer.direction.get(metric)
        proper_stage = (
            _CAUSE_STAGES.get(candidate.cause_code, candidate.stage) == candidate.stage
        )
        explained = (
            candidate.cause_code in answer.causes
            and proper_stage
            and any(
                window == "current"
                and previous is not None
                and (
                    (direction == "down" and value < previous)
                    or (direction == "up" and value > previous)
                )
                for window, value in records
            )
        )
        supported += explained
        supported_top1 |= candidate.rank == 1 and explained
    diagnostic = answer.kind in {"single", "multiple"}
    error = (result.get("error") or "").casefold()
    baseline_start = query.get("baseline", {}).get("start", "")
    dates = [query.get("current", {}).get(key) for key in ("start", "end")]
    duration = (
        (
            datetime.fromisoformat(dates[1]) - datetime.fromisoformat(dates[0])
        ).total_seconds()
        if all(dates)
        else None
    )
    cluster = f"{answer.source_snapshot}/{query.get('scope')}/{baseline_start[:10]}"
    return {
        "evidence_top1": bool(result["top1"] and supported_top1)
        if answer.kind == "single"
        else None,
        "supported_candidates": supported,
        "candidates": len(candidates),
        "verified_references": verified,
        "valid_references": valid,
        "unverifiable_references": unverifiable,
        "references": sum(
            len(item.evidence_ids) + len(item.counterevidence_ids)
            for item in candidates
        ),
        "wrong_refusal": bool(report and report.evidence_strength == "insufficient")
        if diagnostic
        else None,
        "answer_coverage": bool(candidates) if diagnostic else None,
        "normal_identified": bool(
            report and not candidates and report.evidence_strength != "insufficient"
        )
        if answer.kind == "normal"
        else None,
        "false_positive": bool(candidates) if answer.kind == "normal" else None,
        "timeout": "timeout" in error or "timed out" in error,
        "contract_violation": any(
            label in error
            for label in ("invalid_report", "invalid_evidence", "validationerror")
        ),
        "tool_failed": bool(row.get("tool_calls", {}).get("failed")),
        "report_complete": bool(
            report and (report.recommendations or report.missing_data)
        ),
        "recorded_tokens": result["usage"].get("total_tokens"),
        "model_calls": result["usage"].get("model_calls", 0),
        "predicted_cause": candidates[0].cause_code if candidates else None,
        "expected_causes": list(answer.causes),
        "dataset": query.get("dataset"),
        "cluster": cluster,
        "metadata_stratum": [
            query.get("dataset"),
            duration,
            answer.case_id.split("-")[0],
        ],
    }


def compare_runs(baseline: list[dict], optimized: list[dict]) -> dict:
    """Compare independently scored, frozen schedules after matching by case, group and repeat."""
    before = {_key(row): row for row in baseline}
    after = {_key(row): row for row in optimized}
    standard = set("ABCD")
    pairs = {key for key in after if key[1] in standard}
    if (
        len(before) != len(baseline)
        or len(after) != len(optimized)
        or set(before) != pairs
        or not pairs
    ):
        raise ValueError(
            "The frozen runs do not have matching case, group and repeat keys"
        )
    if any(
        any(
            before[key].get(field) != after[key].get(field)
            for field in (
                "kind",
                "dataset",
                "cluster",
                "expected_causes",
            )
        )
        for key in pairs
    ):
        raise ValueError("The paired execution strata or answers differ")

    def lookup(rows, group):
        return {
            (case, repeat): value
            for (case, label, repeat), value in rows.items()
            if label == group
        }

    def summarize(values):
        if not values:
            return None
        by_case = defaultdict(list)
        for key, cluster, change, reference in values:
            by_case[(key, cluster)].append((change, reference))
        clusters = defaultdict(list)
        for (_, cluster), results in by_case.items():
            clusters[cluster].append(tuple(map(mean, zip(*results))))
        grouped = [np.array(rows) for rows in clusters.values()]
        delta, reference = np.vstack(grouped).mean(axis=0)
        interval = None
        probability = None
        if len(grouped) > 1:
            rng = np.random.default_rng(0)
            totals = np.array([rows[:, 0].sum() for rows in grouped])
            counts = np.array([len(rows) for rows in grouped])
            sample = rng.integers(len(grouped), size=(2000, len(grouped)))
            estimates = totals[sample].sum(axis=1) / counts[sample].sum(axis=1)
            interval = np.percentile(estimates, [2.5, 97.5]).tolist()
            probability = min(
                1.0,
                2
                * (
                    1
                    + min(
                        np.count_nonzero(estimates <= 0),
                        np.count_nonzero(estimates >= 0),
                    )
                )
                / (1 + len(estimates)),
            )
        return {
            "cases": len(by_case),
            "clusters": len(clusters),
            "difference": float(delta),
            "relative_difference": float(delta / reference) if reference else None,
            "confidence_95pct": interval,
            "bootstrap_p": probability,
        }

    metrics = (
        "evidence_top1",
        "top1",
        "recall3",
        "f1",
        "success",
        "normal_identified",
        "insufficient",
        "wrong_refusal",
        "elapsed_seconds",
        "recorded_tokens",
        "model_calls",
    )
    after_d = lookup(after, "D")
    old_groups = {group: lookup(before, group) for group in standard}
    new_groups = {group: lookup(after, group) for group in standard}
    best = max(
        sorted(standard),
        key=lambda group: tuple(
            sum(row.get(metric) is True for row in old_groups[group].values())
            for metric in ("evidence_top1", "top1")
        ),
    )
    best_single = max(
        "ABC", key=lambda group: sum(row.get("evidence_top1") is True for row in new_groups[group].values())
    )
    contrasts = {
        "B1-A1": (new_groups["B"], new_groups["A"]),
        "C1-B1": (new_groups["C"], new_groups["B"]),
        "D1-C1": (after_d, new_groups["C"]),
        "D1-A1": (after_d, new_groups["A"]),
        "D1-D0": (after_d, old_groups["D"]),
        "D1-B1": (after_d, new_groups["B"]),
        f"D1-{best}0": (after_d, old_groups[best]),
    }
    if lookup(after, "D-budget") or lookup(after, "C-budget"):
        contrasts["D1-C1-equal-budget"] = (
            lookup(after, "D-budget"),
            lookup(after, "C-budget"),
        )
    output = {}
    for label, (treatment, reference) in contrasts.items():
        if treatment.keys() != reference.keys():
            raise ValueError(f"Unmatched executions for {label}")
        stratified = defaultdict(lambda: defaultdict(list))
        for key, row in treatment.items():
            old = reference[key]
            for metric in metrics:
                left, right = row.get(metric), old.get(metric)
                if left is None or right is None:
                    continue
                item = (
                    key[0],
                    row.get("cluster", key[0]),
                    float(left) - float(right),
                    float(right),
                )
                for stratum in (
                    "all",
                    f"dataset={row.get('dataset')}",
                    f"kind={row['kind']}",
                    *(f"cause={cause}" for cause in row.get("expected_causes", ())),
                ):
                    stratified[stratum][metric].append(item)
        output[label] = {
            name: {metric: summarize(values) for metric, values in rows.items()}
            for name, rows in stratified.items()
        }
    interaction = {}
    for metric in metrics:
        values = []
        for key, row in after_d.items():
            d1, c1, d0, c0 = (
                source[key].get(metric)
                for source in (
                    after_d,
                    new_groups["C"],
                    old_groups["D"],
                    old_groups["C"],
                )
            )
            if all(value is not None for value in (d1, c1, d0, c0)):
                before_gap = float(d0) - float(c0)
                values.append(
                    (
                        key[0],
                        row.get("cluster"),
                        float(d1) - float(c1) - before_gap,
                        before_gap,
                    )
                )
        interaction[metric] = summarize(values)
    output["(D1-C1)-(D0-C0)"] = {"all": interaction}
    comparisons = sorted(
        (detail["bootstrap_p"], name, detail)
        for name, contrast in output.items()
        if (detail := contrast.get("all", {}).get("evidence_top1"))
        and detail["bootstrap_p"] is not None
    )
    adjusted = 0.0
    for index, (probability, _, detail) in enumerate(comparisons):
        adjusted = max(adjusted, min(1.0, probability * (len(comparisons) - index)))
        detail["holm_adjusted_p"] = adjusted
    return {
        "baseline_best_group": best,
        "optimized_best_single_group": best_single,
        "architecture_comparison": f"D1-{best_single}1",
        "contrasts": output,
        "primary_metric": "evidence_top1",
        "minimum_architecture_gain": 0.05,
        "multiple_comparisons": "Holm across overall evidence Top-1 contrasts",
    }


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
    result = {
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
    if "evidence_top1" in rows[0]:
        for name in (
            "evidence_top1",
            "wrong_refusal",
            "answer_coverage",
            "normal_identified",
            "timeout",
            "contract_violation",
            "report_complete",
            "tool_failed",
        ):
            values = [row[name] for row in rows if row[name] is not None]
            result[name] = _ratio(sum(values), len(values))
        for name, numerator, denominator in (
            ("citation_validity", "valid_references", "references"),
            ("citation_verification", "verified_references", "references"),
            ("candidate_support", "supported_candidates", "candidates"),
        ):
            result[name] = _ratio(
                sum(row[numerator] for row in rows),
                sum(row[denominator] for row in rows),
            )
        result["unverifiable_references"] = sum(
            row["unverifiable_references"] for row in rows
        )
        result["tokens_per_execution"] = _ratio(model["total_tokens"], count)
        result["tokens_per_evidence_top1"] = _ratio(
            model["total_tokens"], sum(row["evidence_top1"] is True for row in rows)
        )
        result["confusion"] = [
            {"expected": expected, "predicted": predicted, "count": count}
            for (expected, predicted), count in Counter(
                (row["expected_causes"][0], row["predicted_cause"])
                for row in rows
                if row["kind"] == "single"
            ).items()
        ]
        cases = {
            row["case_id"]: row
            for row in rows
            if row["kind"] == "single" and row["dataset"]
        }
        correct = 0
        for row in cases.values():
            train = [
                other for other in cases.values() if other["cluster"] != row["cluster"]
            ]
            counts = Counter(
                other["expected_causes"][0]
                for other in train
                if other["metadata_stratum"] == row["metadata_stratum"]
            )
            if not counts:
                counts.update(other["expected_causes"][0] for other in train)
            if counts:
                predicted = min(counts, key=lambda cause: (-counts[cause], cause))
                correct += predicted == row["expected_causes"][0]
        result["metadata_only_top1"] = _ratio(correct, len(cases))
    return result
