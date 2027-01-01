import csv
import json
import os
from hashlib import file_digest
from io import StringIO
from pathlib import Path
from tempfile import NamedTemporaryFile

from .cases import _HISTORICAL_REPORTS, CaseAnswer
from .scoring import compare_runs, score_predictions


def _write_text(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        prefix=f".{path.name}-",
        dir=path.parent,
        delete=False,
    ) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_json(path, value):
    _write_text(
        path,
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n",
    )


def _write_jsonl(path, rows):
    _write_text(
        path,
        "".join(
            json.dumps(item, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
            for item in rows
        ),
    )


def _frozen_predictions(directory: Path):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    frozen = directory / "predictions.jsonl"
    if not frozen.is_file():
        raise ValueError("Predictions must be frozen before answers can be read")
    with frozen.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != manifest["predictions_sha256"]:
            raise ValueError("Frozen prediction checksum mismatch")
    predictions = [
        json.loads(line) for line in frozen.read_text(encoding="utf-8").splitlines()
    ]
    return manifest, predictions


def export_results(
    directory: Path,
    answer_paths: list[Path],
    *,
    baseline_directory=None,
    baseline_audit=None,
):
    manifest, predictions = _frozen_predictions(directory)
    comparison = baseline_directory is not None
    enhanced = comparison or manifest.get("scoring_version") == "evidence-v1"
    answers = {}
    for path in answer_paths:
        answer = CaseAnswer.model_validate_json(path.read_bytes())
        if answer.case_id in answers:
            raise ValueError("Duplicate scoring answer")
        answers[answer.case_id] = answer
    rows, groups = score_predictions(
        predictions, answers, manifest["executions"], enhanced=enhanced
    )
    if comparison:
        baseline, original = _frozen_predictions(baseline_directory)
        for key in (
            "prepared_version",
            "scenario_version",
            "source_snapshots",
            "case_snapshots",
            "model",
            "knowledge_version",
            "repeats",
        ):
            if baseline.get(key) != manifest.get(key):
                raise ValueError(f"Comparison requires the same {key}")
        if baseline.get("run_id") == "20270101T031125105526Z-4c6b5d69":
            raise ValueError(
                "The historical freeze must be rescored separately from a concurrent comparison"
            )
        if baseline.get("scoring_version", "evidence-v1") != manifest.get(
            "scoring_version"
        ):
            raise ValueError("Comparison requires the same scoring version")
        if baseline.get("inference") and baseline["inference"] != manifest.get(
            "inference"
        ):
            raise ValueError(
                "Comparison requires the same model settings and execution environment"
            )
        current_inputs = {row["case_id"]: row.get("query") for row in predictions}
        if any(
            row.get("query") != current_inputs[row["case_id"]] for row in predictions
        ):
            raise ValueError(
                "The optimized freeze contains inconsistent inputs for a case"
            )
        for forecast in original:
            if forecast.get("query") != current_inputs[forecast["case_id"]]:
                raise ValueError(
                    f"Comparison input differs for case {forecast['case_id']}"
                )
            task_id = forecast.get("task_id")
            query = forecast.get("query", {})
            summary = query.get("initial_summary", {})
            observed = (baseline_audit or {}).get(task_id, {}).copy()
            for key, row in summary.get("totals", {}).items():
                window, metric = key.split(".", 1)
                observed.setdefault(
                    row["evidence_id"],
                    {
                        "task_id": task_id,
                        "metric": metric,
                        "dimensions": {"window": window},
                        "window_bounds": summary.get("windows", {}).get(window),
                        "value": row["value"],
                    },
                )
            for identifier, entry in forecast.get("evidence", {}).items():
                if identifier in observed:
                    entry.update(observed[identifier])
        original_rows, original_groups = score_predictions(
            original, answers, baseline["executions"], enhanced=True
        )
        paired = compare_runs(original_rows, rows)
        baseline_evidence = directory / "baseline_observations.jsonl"
        _write_jsonl(
            baseline_evidence,
            (
                {"task_id": row.get("task_id"), "evidence": row.get("evidence", {})}
                for row in original
            ),
        )
        with baseline_evidence.open("rb") as stream:
            evidence_checksum = file_digest(stream, "sha256").hexdigest()
        _write_jsonl(directory / "baseline_case_results.jsonl", original_rows)
        _write_json(
            directory / "paired_comparison.json",
            {
                **paired,
                "baseline_run_id": baseline["run_id"],
                "optimized_run_id": manifest["run_id"],
                "baseline_groups": original_groups,
                "scoring_version": manifest["scoring_version"],
                "baseline_observations": "audit"
                if baseline_audit
                else "frozen_metadata_only",
                "baseline_observations_sha256": evidence_checksum,
                "baseline_predictions_sha256": baseline["predictions_sha256"],
            },
        )
    _write_jsonl(directory / "case_results.jsonl", rows)
    _write_jsonl(
        directory / "failures.jsonl", [row for row in rows if not row["success"]]
    )
    _write_json(directory / "metrics.json", groups)

    fields = [
        "group",
        "executions",
        "successes",
        "task_success_rate",
        "top1",
        "recall3",
        "f1",
        "false_positive",
        "insufficient",
        "evidence_accuracy",
        "metric_accuracy",
        "p50_seconds",
        "p95_seconds",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "model_calls",
    ]
    if enhanced:
        fields.extend(("evidence_top1", "candidate_support", "wrong_refusal", "answer_coverage", "normal_identified"))
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fields, extrasaction="ignore")
    writer.writeheader()
    for group, row in groups.items():
        writer.writerow(
            {
                "group": group,
                **row,
                **row["usage"],
                "p50_seconds": row["latency"]["p50"],
                "p95_seconds": row["latency"]["p95"],
            }
        )
    _write_text(directory / "comparison.csv", stream.getvalue())
    report = [
        "# Offline diagnosis benchmark",
        "",
        f"Run **{manifest['run_id']}**",
        "",
        f"Model **{manifest['model']}**, knowledge **{manifest['knowledge_version']}**.",
        f"Git **{manifest['git_commit']}**, working tree **{manifest['working_tree_sha256']}**.",
        "",
        "| Group | Runs | Success | Top 1 | Recall@3 | Multi-cause F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for group, row in groups.items():
        cells = (
            row["executions"],
            row["task_success_rate"],
            row["top1"],
            row["recall3"],
            row["f1"],
        )
        report.append(
            "| "
            + " | ".join(
                (
                    group,
                    *(
                        f"{cell:.4f}"
                        if isinstance(cell, float)
                        else "—"
                        if cell is None
                        else str(cell)
                        for cell in cells
                    ),
                )
            )
            + " |"
        )
    report.extend(("", "## Group details", ""))
    for group, row in groups.items():
        report.extend(
            (
                f"### {group}",
                "",
                "```json",
                json.dumps(row, indent=2, sort_keys=True),
                "```",
                "",
            )
        )
    report.extend(
        (
            "See `case_results.jsonl` for per-case scores and `failures.jsonl` for failures.",
            "The controlled cases use deliberately altered offline observations.",
            "",
        )
    )
    _write_text(directory / "report.md", "\n".join(report))
    if enhanced:
        available = {(row["case_id"], row["group"], row["repeat"]): row for row in rows}
        examples = {}
        for prediction in predictions:
            if prediction["group"] != "D":
                continue
            score = available[(prediction["case_id"], "D", prediction["repeat"])]
            if not score["success"]:
                category = "failure"
            elif score["insufficient"]:
                category = "refusal"
            elif score["kind"] == "multiple":
                category = "multiple_causes"
            elif score["top1"] is False:
                category = "incorrect_diagnosis"
            else:
                category = "completed"
            examples.setdefault(category, {"prediction": prediction, "score": score})
        _write_json(directory / "review_examples.json", examples)
    for prediction in predictions:
        case_id = prediction["case_id"]
        if (
            case_id not in _HISTORICAL_REPORTS or prediction["group"] != "D"
            or prediction["repeat"] != 1 or not prediction.get("report") or not prediction.get("query")
        ):
            continue
        lines = [f"# {_HISTORICAL_REPORTS[case_id][0]} · {case_id}", "",
                 f"Archived task `{prediction['task_id']}`", "",
                 "## Data source and observation window", "", "```json",
                 json.dumps(prediction["query"], indent=2, ensure_ascii=False), "```", "",
                 "## Archived diagnosis", "", "```json",
                 json.dumps(prediction["report"], indent=2, ensure_ascii=False), "```", "",
                 ("Evidence identifiers in the diagnosis refer to this task's persisted observations "
                  "and are also available in the frozen predictions."), ""]
        _write_text(directory / "diagnoses" / f"{case_id}.md", "\n".join(lines))
    return groups
