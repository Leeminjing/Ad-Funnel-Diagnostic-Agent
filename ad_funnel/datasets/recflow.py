from collections import Counter
from contextlib import ExitStack
from datetime import date
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SOURCE_VERSION = "recflow-2024-iclr"
SCOPE = "category"
FLAGS = (
    "prerank_neg",
    "coarse_neg",
    "rank_pos",
    "rank_neg",
    "rerank_pos",
    "rerank_neg",
    "realshow",
)
FEEDBACK = ("effective_view", "long_view", "like", "follow", "forward", "comment")
DIMENSIONS = ("category",)
METRICS = ("candidate_samples", *FLAGS, *(f"{field}_rate" for field in FEEDBACK))
GAPS = (
    "complete_candidate_universe",
    "model_version",
    "customer_strategy",
    "automation_strategy",
    "observational_independence",
)
SCHEMA = pa.schema(
    [
        ("timestamp", pa.timestamp("us", tz="UTC")),
        ("request_id", pa.int64()),
        ("video_id", pa.int64()),
        ("category", pa.string()),
        ("observed_candidate", pa.bool_()),
        ("exposure_source", pa.bool_()),
        *[(name, pa.bool_()) for name in FLAGS],
        *[(name, pa.bool_()) for name in FEEDBACK],
    ]
)


def discover(source: Path) -> list[Path]:
    return sorted(
        path
        for name in ("all_stage", "realshow")
        for path in (source / name).glob("*.feather")
    )


def _file_batches(path, exposure):
    with pa.memory_map(str(path), "r") as stream:
        reader = pa.ipc.open_file(stream)
        names = set(reader.schema.names)
        required = {"request_id", "video_id", "request_timestamp", "category_level_one"}
        if not exposure:
            required.update(FLAGS)
            # The released Feather files call the reranking negative flag final_neg.
            if "rerank_neg" not in names and "final_neg" in names:
                required.remove("rerank_neg")
                required.add("final_neg")
        if missing := required - names:
            raise ValueError(f"{path}: missing RecFlow fields {sorted(missing)}")
        for index in range(reader.num_record_batches):
            raw = reader.get_batch(index)
            fields = raw.select(sorted(required | (names & set(FEEDBACK)))).to_pandas()
            if "final_neg" in fields:
                fields = fields.rename(columns={"final_neg": "rerank_neg"})
            if fields.empty:
                continue
            try:
                stamp = pd.to_numeric(fields.pop("request_timestamp"), errors="raise")
                milliseconds = stamp.astype("int64") >= 10**11
                if milliseconds.any() and not milliseconds.all():
                    raise ValueError("mixed request timestamp units")
                fields["timestamp"] = pd.to_datetime(
                    stamp, unit="ms" if milliseconds.all() else "s", utc=True
                )
                if fields[["request_id", "video_id", "timestamp"]].isna().any().any():
                    raise ValueError("missing request, candidate or timestamp")
                fields["category"] = fields.pop("category_level_one").map(
                    lambda value: str(int(value)) if pd.notna(value) else "unknown"
                )
                fields["observed_candidate"] = not exposure
                fields["exposure_source"] = exposure
                for flag in (*FLAGS, *FEEDBACK):
                    if flag in fields:
                        values = fields[flag]
                        if not values.dropna().isin([0, 1]).all():
                            raise ValueError(f"non-binary {flag}")
                        fields[flag] = values.astype("boolean")
                    elif flag == "realshow":
                        fields[flag] = True
                    else:
                        fields[flag] = False if flag in FLAGS else pd.NA
                yield fields
            except (ValueError, TypeError) as error:
                raise ValueError(
                    f"{path}: Feather record batch {index}: {error}"
                ) from error


def normalize(files, source, directory, counts):
    from .snapshot import _write_partitions

    by_day = {}
    for path in files:
        try:
            day = date.fromisoformat(path.stem)
        except ValueError as error:
            raise ValueError(
                f"{path}: expected a YYYY-MM-DD Feather filename"
            ) from error
        by_day.setdefault(day.isoformat(), {})[path.parent.name] = path
    matched = sorted(
        day for day, paths in by_day.items() if set(paths) == {"all_stage", "realshow"}
    )
    if len(matched) != len(by_day):
        raise ValueError(
            "RecFlow requires matching all_stage and realshow files for each selected date"
        )

    stats = Counter()
    for day in matched:
        paths = by_day[day]
        with ExitStack() as resources:
            writers = {}
            for kind, path in paths.items():
                for rows in _file_batches(path, kind == "realshow"):
                    stats[f"{kind}_rows"] += len(rows)
                    buckets = rows["request_id"] % 64
                    for number, block in rows.groupby(buckets):
                        if number not in writers:
                            writers[number] = resources.enter_context(
                                pq.ParquetWriter(
                                    directory / f"stage-{number:02}.tmp", SCHEMA
                                )
                            )
                        writers[number].write_table(
                            pa.Table.from_pandas(
                                block, schema=SCHEMA, preserve_index=False
                            )
                        )
        for path in sorted(directory.glob("stage-*.tmp")):
            rows = pq.read_table(path).to_pandas()
            path.unlink()
            keys = ["request_id", "video_id"]
            # Realshow is the exposure truth. Only it can supply outcome denominators.
            for field in FEEDBACK:
                rows[field] = rows[field].astype("boolean").where(rows["exposure_source"])
            aggregations = {"timestamp": "min", "category": "first"}
            aggregations.update(
                {
                    field: "max"
                    for field in SCHEMA.names
                    if field
                    not in (
                        *keys,
                        "timestamp",
                        "category",
                    )
                }
            )
            joined = rows.groupby(keys, sort=False, as_index=False).agg(aggregations)
            stats["duplicate_or_joined_rows"] += len(rows) - len(joined)
            stats["exposures_without_stage_records"] += int(
                (joined["exposure_source"] & ~joined["observed_candidate"]).sum()
            )
            stats["stage_exposures_without_feedback_rows"] += int(
                (joined["realshow"] & ~joined["exposure_source"]).sum()
            )
            joined["realshow"] = joined["exposure_source"]
            _write_partitions(directory, joined, SCHEMA, counts)
    return {
        "events": dict(stats),
        "release_days": matched,
        "gaps": list(GAPS),
        "dimensions": list(DIMENSIONS),
        "sampling": "observed candidates and linked real exposures",
    }


def _totals(rows):
    exposed = rows.loc[rows["exposure_source"]]
    candidates = rows.loc[rows["observed_candidate"]]
    return Counter(
        {
            "rows": len(rows),
            "candidate_samples": len(candidates),
            "realshow": len(exposed),
            **{
                flag: int(candidates[flag].sum())
                for flag in FLAGS
                if flag != "realshow"
            },
            **{field: int(exposed[field].sum()) for field in FEEDBACK},
            **{f"{field}_observed": int(exposed[field].count()) for field in FEEDBACK},
        }
    )


def _metric(counts, metric):
    if not counts["rows"]:
        return None, "no_covered_observations"
    if metric.endswith("_rate") and (field := metric[:-5]) in FEEDBACK:
        observed = counts[f"{field}_observed"]
        if not observed:
            return None, "no_observed_exposure_feedback"
        return counts[field] / observed, None
    if metric in METRICS:
        return counts[metric], None
    return None, "unsupported_sample_metric"


def observe(
    current_rows,
    baseline_rows,
    current,
    baseline,
    metrics,
    dimension,
    coverage,
    trace_limit,
):
    if dimension is not None and dimension not in DIMENSIONS:
        raise ValueError(f"Unsupported RecFlow dimension {dimension}")
    traces = []

    def collect(frames, include_trace):
        totals = {None: Counter()}
        for rows in frames:
            totals[None].update(_totals(rows))
            if dimension:
                for group, items in rows.groupby(dimension):
                    totals.setdefault(str(group), Counter()).update(_totals(items))
            if include_trace and len(traces) < trace_limit:
                # Preserve all observed candidates for the selected request within this batch.
                for request_id, items in rows.groupby("request_id", sort=False):
                    request_trace = {
                        "request_id": int(request_id),
                        "timestamp": items["timestamp"].min().isoformat(),
                        "candidates": [],
                        "candidate_sample_rows_in_batch": len(items),
                    }
                    for row in items.head(12).itertuples(index=False):
                        request_trace["candidates"].append(
                            {
                                "video_id": int(row.video_id),
                                "category": row.category,
                                "observed_stages": [
                                    flag for flag in FLAGS if getattr(row, flag)
                                ],
                                "effective_view": (
                                    bool(row.effective_view)
                                    if pd.notna(row.effective_view)
                                    else None
                                ),
                            }
                        )
                    traces.append(request_trace)
                    if len(traces) == trace_limit:
                        break
        return totals

    before, after = collect(baseline_rows, False), collect(current_rows, True)
    groups = sorted((set(before) | set(after)) - {None})
    groups.sort(
        key=lambda group: (
            -abs(
                after.get(group, Counter())["realshow"]
                - before.get(group, Counter())["realshow"]
            ),
            -abs(
                after.get(group, Counter())["candidate_samples"]
                - before.get(group, Counter())["candidate_samples"]
            ),
            group,
        )
    )
    gaps = set(GAPS)
    if len(groups) > 24:
        gaps.add("only_largest_24_metric_groups_returned")
    slices = []
    for name, values in (("baseline", before), ("current", after)):
        for group in [None, *groups[:24]]:
            counts = values.get(group, Counter())
            for metric in metrics:
                value, gap = _metric(counts, metric)
                if metric in coverage.get("masked", ()):
                    value, gap = None, "metric_unavailable"
                if gap:
                    gaps.add(gap)
                field = metric.removesuffix("_rate")
                measured_feedback = field != metric and field in FEEDBACK
                slices.append(
                    {
                        "metric": metric,
                        "value": value,
                        "dimensions": {
                            "window": name,
                            **({dimension: group} if group is not None else {}),
                        },
                        "reason": gap,
                        "numerator": (counts[field] if measured_feedback else value)
                        if value is not None
                        else None,
                        "denominator": counts[f"{field}_observed"]
                        if measured_feedback
                        and (
                            value is not None or gap == "no_observed_exposure_feedback"
                        )
                        else None,
                        "unit": "logged_exposure"
                        if measured_feedback or metric == "realshow"
                        else "sampled_candidate",
                    }
                )
    return {
        "slices": slices,
        "traces": traces,
        "decomposition": [],
        "group_coverage": {"total": len(groups), "returned": min(24, len(groups))},
        "gaps": sorted(gaps),
        "statistics": {
            "sampling": {"reason": "sampled_stages_without_independent_units"}
        },
        "basis": "stage_sample_counts_and_real_exposure_feedback",
    }
