import csv
import json
import os
from io import StringIO
from pathlib import Path
from tempfile import NamedTemporaryFile

from .cases import _HISTORICAL_REPORTS, CaseAnswer
from .scoring import score_predictions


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


def export_results(directory: Path, answer_paths: list[Path]):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    frozen = directory / "predictions.jsonl"
    if not frozen.is_file():
        raise ValueError("Predictions must be frozen before answers can be read")
    from hashlib import file_digest

    with frozen.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != manifest["predictions_sha256"]:
            raise ValueError("Frozen prediction checksum mismatch")
    predictions = [
        json.loads(line) for line in frozen.read_text(encoding="utf-8").splitlines()
    ]
    answers = {}
    for path in answer_paths:
        answer = CaseAnswer.model_validate_json(path.read_bytes())
        if answer.case_id in answers:
            raise ValueError("Duplicate scoring answer")
        answers[answer.case_id] = answer
    rows, groups = score_predictions(predictions, answers, manifest["executions"])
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
