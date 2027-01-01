import asyncio
import json
import os
import subprocess
from collections import Counter
from contextlib import contextmanager
from datetime import UTC, datetime
from hashlib import file_digest, sha256
from pathlib import Path
from time import monotonic
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

import httpx

from ..agents.model import TaskTokenBudget
from ..agents.orchestrator import DIAGNOSIS_INSTRUCTIONS
from ..artifacts.task import Report, Source, Task, TaskRequest
from ..composition import _offline_application
from ..datasets import DatasetSnapshot
from ..gateway import Operation
from .cases import BenchmarkCase, CaseInput
from .reporting import _frozen_predictions, _write_json, _write_jsonl, export_results

_GROUPS = ("A", "B", "C", "D")
_REPEATS = 3
_SCORING_VERSION = "evidence-v1"
_MATCHED_BUDGET = 80_000


class BenchmarkRunner:
    def __init__(self, workspace: Path):
        self._workspace = workspace
        self._results = workspace / "results"

    async def run(self):
        self._results.mkdir(parents=True, exist_ok=True)
        with _run_lock(self._results / ".writer.lock"):
            pending = [
                path
                for path in sorted(self._results.glob("*/manifest.json"))
                if not _load(path).get("predictions_sha256")
            ]
            if len(pending) > 1:
                raise ValueError(
                    "There is more than one unfinished run in this workspace"
                )
            resume = _load(pending[0]) if pending else None
            prepared, spec, cases = self._cases(
                resume["prepared_version"] if resume else None
            )
            git_commit, dirty = _code_version()
            if resume and (resume["git_commit"], resume["working_tree_sha256"]) != (
                git_commit,
                dirty,
            ):
                raise ValueError(
                    "Restore the recorded code state to resume the unfinished run"
                )
            if resume and (
                resume.get("inputs_sha256") != spec.get("inputs_sha256")
                or resume.get("scoring_version") != _SCORING_VERSION
            ):
                raise ValueError(
                    "Restore the recorded inputs and scoring version to resume"
                )
            app = self._app(
                cases, knowledge_version=resume["knowledge_version"] if resume else None
            )
            run_id = resume["run_id"] if resume else _run_id()
            directory = self._results / run_id
            directory.mkdir(exist_ok=True)
            groups = (
                (*_GROUPS, "C-budget", "D-budget")
                if any(key.startswith("B-") for key in cases)
                else _GROUPS
            )
            entries = [
                {"case_id": case.case_id, "group": group, "repeat": repeat}
                for case in cases.values()
                for repeat in range(1, _REPEATS + 1)
                for group in groups
            ]
            async with app.router.lifespan_context(app):
                inference = {
                    "endpoint": getattr(app.state.model, "endpoint", None),
                    "timeout_seconds": 240,
                    "concurrency": 12,
                    "thinking": True,
                }
                manifest = resume or {
                    "run_id": run_id,
                    "model": app.state.model.model_id,
                    "groups": list(groups),
                    "matched_token_ceiling": _MATCHED_BUDGET
                    if groups != _GROUPS
                    else None,
                    "repeats": _REPEATS,
                    "git_commit": git_commit,
                    "working_tree_sha256": dirty,
                    "prepared_version": spec["version"],
                    "scenario_version": spec["scenario_version"],
                    "inputs_sha256": spec.get("inputs_sha256"),
                    "scoring_version": _SCORING_VERSION,
                    "inference": inference,
                    "source_snapshots": spec["source_snapshots"],
                    "case_snapshots": {
                        case.case_id: case.snapshot for case in cases.values()
                    },
                    "knowledge_version": app.state.knowledge_version,
                    "retrieval_evaluation": app.state.retrieval,
                    "executions": entries,
                }
                if manifest["model"] != app.state.model.model_id:
                    raise ValueError(
                        "Restore the recorded model to resume the unfinished run"
                    )
                if (
                    manifest["inference"] != inference
                    or manifest["knowledge_version"] != app.state.knowledge_version
                ):
                    raise ValueError(
                        "Restore the recorded inference settings and knowledge version to resume"
                    )
                if manifest["executions"] != entries:
                    raise ValueError(
                        "Frozen experiment schedule differs from the prepared case set"
                    )
                manifest_path = directory / "manifest.json"
                _write_json(manifest_path, manifest)
                async with self._client(app) as client:
                    async def execute(entry):
                        case_id, group, repeat = (
                            entry["case_id"],
                            entry["group"],
                            entry["repeat"],
                        )
                        location = (
                            directory
                            / "checkpoints"
                            / f"{case_id}-{group}-{repeat}.json"
                        )
                        if location.exists():
                            prediction = _load(location)
                            if any(
                                prediction.get(key) != value
                                for key, value in entry.items()
                            ):
                                raise ValueError(f"Checkpoint key mismatch: {location}")
                        else:
                            prediction = await self._execute(
                                app, client, cases[case_id], run_id, group, repeat
                            )
                            _write_json(location, prediction)
                        return prediction

                    # Independent tasks may finish out of order. Keep the frozen file in
                    # schedule order and persist each completed task immediately.
                    pending_entries = iter(enumerate(entries))
                    predictions = [None] * len(entries)

                    async def worker():
                        for position, entry in pending_entries:
                            predictions[position] = await execute(entry)

                    async with asyncio.TaskGroup() as group:
                        for _ in range(min(12, len(entries))):
                            group.create_task(worker())
            path = directory / "predictions.jsonl"
            _write_jsonl(path, predictions)
            with path.open("rb") as stream:
                manifest["predictions_sha256"] = file_digest(
                    stream, "sha256"
                ).hexdigest()
            _write_json(manifest_path, manifest)
            export_results(
                directory,
                [prepared / "answers" / f"{case_id}.json" for case_id in cases],
            )
            return directory

    async def _diagnose(self, case_id: str):
        _, _, cases = self._cases()
        if case_id not in cases:
            raise ValueError(f"Unknown diagnosis case: {case_id}")
        app = self._app({case_id: cases[case_id]})
        run_id = _run_id()
        async with app.router.lifespan_context(app):
            async with self._client(app) as client:
                result = await self._execute(
                    app, client, cases[case_id], run_id, "D", 1
                )
            result["knowledge_version"] = app.state.knowledge_version
            result["model"] = app.state.model.model_id
        result["inputs"] = cases[case_id].model_dump(mode="json")
        path = self._workspace / "diagnoses" / f"{case_id}-{run_id}.json"
        _write_json(path, result)
        if result["error"]:
            raise RuntimeError(f"Diagnosis failed ({result['error']}); see {path}")
        return path

    def _score(self, baseline_workspace: Path | None = None):
        candidates = [
            path
            for path in sorted(self._results.glob("*/manifest.json"))
            if _load(path).get("predictions_sha256")
        ]
        if not candidates:
            raise ValueError("No frozen benchmark run is available")
        chosen = candidates[-1]
        run = _load(chosen)
        prepared, _, cases = self._cases(run["prepared_version"])
        answers = [prepared / "answers" / f"{name}.json" for name in cases]
        with _run_lock(self._results / ".writer.lock"):
            if baseline_workspace is None:
                export_results(chosen.parent, answers)
                return chosen.parent
            if baseline_workspace == self._workspace:
                raise ValueError("The baseline must use a separate workspace")
            baselines = [
                path
                for path in sorted(
                    (baseline_workspace / "results").glob("*/manifest.json")
                )
                if _load(path).get("predictions_sha256")
            ]
            if not baselines:
                raise ValueError("No frozen baseline run is available")
            baseline_directory = baselines[-1].parent
            baseline, records = _frozen_predictions(baseline_directory)
            reference_case_dir, _, _ = BenchmarkRunner(baseline_workspace)._cases(
                baseline["prepared_version"]
            )
            if any(
                answer.read_bytes()
                != (reference_case_dir / "answers" / answer.name).read_bytes()
                for answer in answers
            ):
                raise ValueError("The baseline and optimized answer keys differ")
            audit = {}
            if (
                baseline_workspace / "config.yaml"
            ).is_file() and "scoring_version" not in baseline:
                store = _offline_application(
                    baseline_workspace, diagnosis_context=({}, {})
                ).state.store
                audit = asyncio.run(
                    self._historical_observations(store, records),
                    loop_factory=asyncio.SelectorEventLoop,
                )
            export_results(
                chosen.parent,
                answers,
                baseline_directory=baseline_directory,
                baseline_audit=audit,
            )
        return chosen.parent

    def _cases(self, version=None):
        catalog = self._workspace / "prepared"
        version = version or _load(catalog / "current.json")["version"]
        if not _version(version):
            raise ValueError("Invalid prepared case set version")
        path = catalog / version
        manifest = _load(path / "manifest.json")
        if manifest["version"] != version:
            raise ValueError("Prepared case set did not match its version")
        cases = {}
        checksum = sha256()
        for case_id in manifest["case_ids"]:
            if Path(case_id).name != case_id:
                raise ValueError("Invalid prepared case ID")
            content = (path / "inputs" / f"{case_id}.json").read_bytes()
            checksum.update(sha256(content).digest())
            case = CaseInput.model_validate_json(content)
            if case.case_id != case_id or case_id in cases:
                raise ValueError("Invalid or duplicate case identity")
            cases[case.case_id] = case
        actual = checksum.hexdigest()
        if manifest.get("inputs_sha256", actual) != actual:
            raise ValueError("Prepared case inputs do not match their frozen checksum")
        manifest["inputs_sha256"] = actual
        return path, manifest, cases

    def _app(self, cases, *, knowledge_version=None):
        contexts, queries, snapshots = {}, {}, {}
        for key, case in cases.items():
            if not _version(case.snapshot):
                raise ValueError("Invalid case snapshot version")
            if case.snapshot not in snapshots:
                snapshot = DatasetSnapshot(
                    self._workspace / "snapshots" / case.snapshot
                )
                if snapshot.manifest["dataset"] != case.dataset:
                    raise ValueError("Case dataset differs from its snapshot")
                snapshots[case.snapshot] = snapshot
            contexts[(key,)], queries[(key,)] = BenchmarkCase._runtime(
                case, snapshots[case.snapshot]
            )
        return _offline_application(
            self._workspace,
            diagnosis_context=(contexts, queries),
            knowledge_version=knowledge_version,
        )

    @staticmethod
    def _client(app):
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://offline",
            headers={"Authorization": app.state.authorization},
        )

    async def _execute(self, app, client, case, run_id, group, repeat):
        task_id = uuid5(
            NAMESPACE_URL, f"ad-funnel/{run_id}/{case.case_id}/{group}/{repeat}"
        )
        state = app.state
        task = Task(
            task_id=task_id,
            caller=state.gateway.identity.caller,
            request=TaskRequest(
                source=Source.QUESTION,
                objective=case.objective,
                scope=(case.case_id,),
            ),
        )
        start = monotonic()
        report = None
        error = None
        evidence = {
            item["evidence_id"]: {
                "metric": key.split(".", 1)[1],
                "window": key.split(".", 1)[0],
                "dimensions": {"window": key.split(".", 1)[0]},
                "window_bounds": case.initial_summary["windows"][key.split(".", 1)[0]],
                "value": item["value"],
                "task_id": str(task_id),
            }
            for key, item in case.initial_summary["totals"].items()
        }
        try:
            if group.endswith("-budget"):
                previous, _, _ = await self._telemetry(state.store, task_id)
                if previous.get("missing_usage"):
                    raise ValueError(
                        "Cannot resume budgeted inference with missing earlier token usage"
                    )
                state.model.task_token_budgets[task_id] = TaskTokenBudget(
                    _MATCHED_BUDGET, previous.get("total_tokens", 0)
                )
            if group in {"D", "D-budget"}:
                response = await client.post(
                    f"/tasks/{Source.QUESTION}",
                    headers={"Idempotency-Key": str(task_id)},
                    json={"objective": case.objective, "scope": [case.case_id]},
                )
                if response.status_code != 409:
                    response.raise_for_status()
                async with asyncio.timeout(900):
                    await state.temporal.get_workflow_handle(str(task_id)).result()
                retrieved = await client.get(f"/tasks/{task_id}/report")
                retrieved.raise_for_status()
                report = Report.model_validate_json(retrieved.content)
                if not await state.evaluation.sample(1, task_id):
                    raise ValueError("The full system did not archive the task")
            else:
                await state.store.accept(task)
                await state.store.start_analysis(task_id)
                async with asyncio.timeout(900):
                    report = await self._single(
                        state, task, case, group.removesuffix("-budget")
                    )
            if report.experiment is not None or report.remediation is not None:
                raise ValueError(
                    "An offline prediction included a platform write result"
                )
        except Exception as failure:  # noqa: BLE001 - freeze each failed execution and continue
            report = None
            reasons = []
            for _ in range(5):
                reasons.append(f"{type(failure).__name__}: {str(failure)[:240]}")
                cause = getattr(failure, "cause", None) or failure.__cause__
                if cause is None or not isinstance(cause, Exception):
                    break
                failure = cause
            error = " / ".join(reasons)[:700]
        finally:
            if group.endswith("-budget"):
                state.model.task_token_budgets.pop(task_id, None)
        elapsed = monotonic() - start
        usage, calls, recorded = await self._telemetry(state.store, task_id)
        evidence.update(recorded)
        if group.endswith("-budget") and usage.get("total_tokens", 0) > _MATCHED_BUDGET:
            error = "token_budget_exceeded"
            report = None
        if report and any(
            not {*finding.evidence_ids, *finding.counterevidence_ids} <= evidence.keys()
            for finding in report.diagnosis or ()
        ):
            error = "invalid_evidence_reference"
            report = None
        return {
            "group": group,
            "repeat": repeat,
            "case_id": case.case_id,
            "task_id": str(task_id),
            "error": error,
            "report": report.model_dump(mode="json") if report else None,
            "query": case.model_dump(mode="json"),
            "elapsed_seconds": elapsed,
            "usage": usage,
            "tool_calls": calls,
            "evidence": evidence,
        }

    @staticmethod
    async def _single(state, task, case, group):
        arguments = {
            "start": case.current.start.isoformat(),
            "end": case.current.end.isoformat(),
            "metrics": list(case.metrics),
        }

        async def metrics():
            result = await state.gateway.invoke(
                task, Operation.METRIC_SLICES, arguments
            )
            totals, grouped = [], []
            for row in result["slices"]:
                # Window totals in the initial summary carry a different valid ID.
                if len(row["dimensions"]) == 1:
                    if row["reason"] or row["denominator"] is not None:
                        totals.append(row)
                else:
                    grouped.append(
                        {
                            key: row[key]
                            for key in ("metric", "value", "dimensions", "evidence_id")
                        }
                    )
            analysis = result["analysis"]
            contributors = sorted(
                analysis["decomposition"],
                key=lambda row: (
                    -sum(
                        abs(row[key])
                        for key in ("structure", "within", "entered_or_left")
                    )
                ),
            )
            preview = [
                row
                for window in ("baseline", "current")
                for row in [
                    item for item in grouped if item["dimensions"]["window"] == window
                ][:40]
            ]
            return {
                "totals": totals,
                "grouped_preview": preview,
                "grouped_available": len(grouped),
                "largest_contributions": contributors[:8],
                "gaps": result["gaps"],
                "provenance": analysis["provenance"],
            }

        async def traces():
            return await state.gateway.invoke(task, Operation.LINK_TRACES, arguments)

        async def baseline():
            return await state.gateway.invoke(
                task, Operation.MODEL_BASELINE, {"plan": arguments}
            )

        async def knowledge():
            citations = await state.knowledge.search(
                case.objective, limit=5, version=state.knowledge_version
            )
            return {"citations": [item.model_dump(mode="json") for item in citations]}

        tools = {}
        if group in {"B", "C"}:
            tools.update(
                metrics=("Observed metrics and group contributions", metrics),
                traces=("Scoped auction or candidate observations", traces),
                baseline=("Historical baseline observations", baseline),
            )
        if group == "C":
            tools["knowledge"] = ("Fixed knowledge version", knowledge)
        return await state.model.ask(
            task,
            "benchmark_single",
            "Analyze only the scoped comparison using supplied observations. "
            + DIAGNOSIS_INSTRUCTIONS
            + " Cross-check metric formulas, denominators, cutoffs and independently observed "
            "stages. Verify each candidate against plausible alternatives and cite exact observed "
            "metric, dimensions and value. A correct refusal identifies the missing evidence.",
            {
                "objective": task.request.objective,
                "initial_summary": case.initial_summary,
            },
            Report,
            tools,
        )

    @staticmethod
    async def _historical_observations(store, records):
        identifiers = [UUID(row["task_id"]) for row in records if row.get("task_id")]
        observed = {}
        async with (
            await store.connect() as conn,
            conn.cursor(name="benchmark_evidence") as cursor,
        ):
            await cursor.execute(
                "SELECT task_id, result FROM tool_audit WHERE task_id = ANY(%s) AND outcome = 'succeeded'",
                (identifiers,),
            )
            async for row in cursor:
                task_id = str(row["task_id"])
                observed.setdefault(task_id, {}).update(
                    _audit_observations(row["result"], task_id)
                )
        return observed

    @staticmethod
    async def _telemetry(store, task_id):
        usage, calls = Counter(), Counter()
        evidence = {}
        async with await store.connect() as conn:
            models = await conn.execute(
                "SELECT result FROM model_calls WHERE task_id = %s", (task_id,)
            )
            for row in await models.fetchall():
                usage["model_calls"] += 1
                raw = (row["result"] or {}).get("_usage")
                calls["knowledge"] += sum(
                    call.get("function", {}).get("name") == "knowledge"
                    for call in (row["result"] or {}).get("tool_calls", ())
                )
                if not raw or any(
                    raw.get(key) is None
                    for key in (
                        "prompt_tokens",
                        "completion_tokens",
                        "total_tokens",
                    )
                ):
                    usage["missing_usage"] += 1
                if raw:
                    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                        if isinstance(raw.get(key), int):
                            usage[key] += raw[key]
            tool_rows = await conn.execute(
                """SELECT operation, outcome, result FROM tool_audit
                WHERE task_id = %s AND outcome <> 'started'""",
                (task_id,),
            )
            for row in await tool_rows.fetchall():
                calls[row["operation"]] += 1
                if row["outcome"] != "succeeded":
                    calls["failed"] += 1
                    continue
                evidence.update(_audit_observations(row["result"], str(task_id)))
        return dict(usage), dict(calls), evidence


def _audit_observations(result, task_id):
    result = result or {}
    provenance = (
        result.get("provenance")
        or (result.get("analysis") or {}).get("provenance")
        or {}
    )
    windows = provenance.get("windows", {})
    observations = {}
    for record in (
        *result.get("slices", ()),
        *result.get("observations", ()),
        *result.get("window_totals", ()),
        *result.get("traces", ()),
    ):
        if identifier := record.get("evidence_id"):
            dimensions = record.get("dimensions", {})
            label = dimensions.get("window")
            observations[identifier] = {
                "metric": record.get("metric"),
                "window": label,
                "dimensions": dimensions,
                "window_bounds": record.get("window") or windows.get(label),
                "value": record.get("value"),
                "task_id": task_id,
            }
    return observations


def _run_id():
    return f"{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}-{uuid4().hex[:8]}"


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _version(value):
    return (
        isinstance(value, str)
        and len(value) == 64
        and set(value) <= set("0123456789abcdef")
    )


def _code_version():
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    delta = subprocess.check_output(["git", "diff", "--binary", "HEAD"])
    digest = sha256(delta)
    untracked = subprocess.check_output(
        ["git", "ls-files", "-z", "--others", "--exclude-standard"]
    )
    for raw in sorted(filter(None, untracked.split(b"\0"))):
        digest.update(raw)
        with Path(os.fsdecode(raw)).open("rb") as stream:
            digest.update(file_digest(stream, "sha256").digest())
    return revision, digest.hexdigest()


@contextmanager
def _run_lock(path):
    with path.open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt

            acquire = lambda: msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            release = lambda: msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            acquire = lambda: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            release = lambda: fcntl.flock(lock, fcntl.LOCK_UN)
        try:
            acquire()
        except OSError as error:
            raise RuntimeError(
                "Another benchmark writer holds this workspace"
            ) from error
        try:
            yield
        finally:
            lock.seek(0)
            release()
