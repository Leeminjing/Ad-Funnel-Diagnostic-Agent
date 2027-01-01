import bz2
import gzip
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from datetime import timedelta, timezone
from itertools import islice
from multiprocessing import get_context
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SOURCE_VERSION = "ipinyou-contest-s2-s3-v2"
SCOPE = "advertiser"
DIMENSIONS = ("advertiser", "region", "exchange", "slot")
ADVERTISERS = ("1458", "3358", "3386", "3427", "3476", "2259", "2261", "2821", "2997")
METRICS = (
    "impressions",
    "clicks",
    "conversions",
    "win_rate",
    "ctr",
    "cvr",
    "cpm",
    "cpc",
    "cpa",
    "spend",
)
GAPS = (
    "model_version", "unobserved_ranking_stages", "customer_strategy",
    "automation_strategy", "observational_independence",
)
_TIMEZONE = timezone(timedelta(hours=8))
_CODES = {"bid": 0, "imp": 1, "clk": 2, "conv": 3}
_NAME = re.compile(
    r"^(bid|imp|clk|conv|test|testing|leaderboard)(?=[0-9_.-]|$)", re.IGNORECASE
)
_SCHEMA_FIELDS = [
    ("bid_id", pa.string()),
    ("timestamp", pa.timestamp("us", tz="UTC")),
    ("advertiser", pa.string()),
    ("region", pa.string()),
    ("exchange", pa.string()),
    ("slot", pa.string()),
    ("bid_price", pa.int64()),
    ("paying_price", pa.int64()),
    ("bid", pa.bool_()),
    ("impression", pa.bool_()),
    ("click", pa.bool_()),
    ("reported_clicks", pa.int64()),
    ("conversion", pa.bool_()),
    ("test", pa.bool_()),
    ("policy_signal", pa.bool_()),
    ("conversion_visible_at", pa.timestamp("us", tz="UTC")),
]
SCHEMA = pa.schema(_SCHEMA_FIELDS)


def discover(source: Path) -> list[Path]:
    return sorted(
        path
        for path in source.rglob("*")
        if path.is_file()
        and (_NAME.match(path.name) or _testing(path))
        and path.suffix.lower() in {".txt", ".log", ".tsv", ".gz", ".bz2"}
        and "training1st" not in path.parts
        and "testing1st" not in path.parts
    )


def _testing(path):
    return any(
        part.lower() in {"testing2nd", "testing3rd"} for part in path.parent.parts
    )


def _records(path):
    match = _NAME.match(path.name)
    name = match[1].lower() if match else "test"
    test = name not in _CODES or _testing(path)
    if name in _CODES and name != "imp":
        test = False
    open_file = {".gz": gzip.open, ".bz2": bz2.open}.get(path.suffix.lower(), open)
    with open_file(
        path, "rt", encoding="utf-8", errors="replace", newline=""
    ) as stream:
        for line_no, line in enumerate(stream, 1):
            cells = line.rstrip("\r\n").split("\t")
            try:
                if name == "bid":
                    if len(cells) not in (20, 21):
                        raise ValueError("expected 20 bid fields and optional trailing user tags")
                    event = 0
                    region, exchange, slot, price, advertiser = (
                        cells[i] for i in (5, 7, 11, 18, 19)
                    )
                    paid, clicks, conversions = 0, 0, False
                else:
                    # Some released records end immediately after the advertiser.
                    if len(cells) not in ((26,) if test else (23, 24)):
                        raise ValueError(
                            "expected season 2/3 event fields and two testing labels when applicable"
                        )
                    event = int(cells[2])
                    if event != (1 if test else _CODES[name]):
                        raise ValueError("log type disagrees with the file")
                    region, exchange, slot, price, advertiser = (
                        cells[i] for i in (6, 8, 12, 19, 22)
                    )
                    paid = int(cells[20]) if event == 1 else 0
                    clicks, conversions = 0, False
                    if test:
                        click_count, conversion_flag = map(int, cells[-2:])
                        if click_count < 0 or conversion_flag not in (0, 1):
                            raise ValueError("invalid appended click/conversion labels")
                        clicks, conversions = click_count, bool(conversion_flag)
                if advertiser not in ADVERTISERS:
                    raise ValueError(f"unexpected season 2/3 advertiser {advertiser!r}")
                timestamp = cells[1]
                if len(timestamp) != 17 or not timestamp.isdecimal():
                    raise ValueError("invalid millisecond timestamp")
                bid_price = int(price) if event <= 1 else 0
                if not cells[0] or min(bid_price, paid) < 0:
                    raise ValueError("missing bid ID or negative price")
                yield (
                    cells[0],
                    timestamp,
                    cells[2 if event == 0 else 3],
                    advertiser,
                    region,
                    exchange,
                    slot,
                    bid_price,
                    paid,
                    event,
                    test,
                    clicks,
                    conversions,
                )
            except (ValueError, IndexError) as error:
                raise ValueError(f"{path}:{line_no}: {error}") from error


def _stage(files, directory):
    directory.mkdir()
    columns = (
        "bid_id",
        "time",
        "release_user",
        "advertiser",
        "region",
        "exchange",
        "slot",
        "bid_price",
        "paying_price",
        "event",
        "test",
        "test_click",
        "test_conversion",
    )
    stats = Counter()
    availability = set()
    advertisers = set()
    with ExitStack() as resources:
        writers = {}
        for path in files:
            records = _records(path)
            while chunk := list(islice(records, 65536)):
                values = pd.DataFrame.from_records(chunk, columns=columns)
                try:
                    times = pd.to_datetime(values.pop("time"), format="%Y%m%d%H%M%S%f")
                    values["timestamp"] = times.dt.tz_localize(_TIMEZONE).dt.tz_convert(
                        "UTC"
                    )
                except ValueError as error:
                    raise ValueError(
                        f"{path}: malformed timestamp after {stats['raw_events']} events: {error}"
                    ) from error
                stats["raw_events"] += len(values)
                advertisers.update(values["advertiser"].unique())
                for event, test in (
                    values[["event", "test"]].drop_duplicates().itertuples(index=False)
                ):
                    availability.add("testing" if test else str(event))
                bucket = pd.util.hash_pandas_object(values["bid_id"], index=False) % 128
                table = pa.Table.from_pandas(values, preserve_index=False)
                for number, positions in values.groupby(bucket).indices.items():
                    if number not in writers:
                        file = directory / f"stage-{number:03}.tmp"
                        writers[number] = resources.enter_context(
                            pq.ParquetWriter(file, table.schema)
                        )
                    writers[number].write_table(table.take(positions))
    return stats, availability, advertisers


def normalize(files, source, directory, counts):
    from .snapshot import _write_partitions

    # Independent compressed streams can be decoded in parallel. Route equal
    # auction IDs to the same shard even when events span files and dates.
    if len(files) > 1 and sum(p.stat().st_size for p in files) > 64 * 1024**2:
        with ProcessPoolExecutor(max_workers=3, mp_context=get_context("spawn")) as pool:
            jobs = [
                pool.submit(_stage, files[i::3], directory / str(i)) for i in range(3)
            ]
            parts = [job.result() for job in jobs]
    else:
        parts = [_stage(files, directory / "0")]
    stats = Counter()
    availability = set()
    advertisers = set()
    for events, types, scopes in parts:
        stats.update(events)
        availability.update(types)
        advertisers.update(scopes)
    if not {"1", "testing"} & availability:
        raise ValueError("iPinYou input requires impression records")
    for shard in sorted({path.name for path in directory.glob("*/stage-*.tmp")}):
        paths = sorted(directory.glob(f"*/{shard}"))
        values = pq.read_table(paths).to_pandas()
        for path in paths:
            path.unlink()
        keys = ["test", "bid_id", "advertiser"]
        values = values.sort_values("timestamp", kind="stable")
        # A released bid ID can occur at several distinct times. Preserve those
        # impressions, without multiplying them in a many-to-many bid join.
        def auctions(event):
            raw = values.loc[values["event"] == event]
            unique = raw.drop_duplicates([*keys, "timestamp", "release_user"]).copy()
            stats["duplicate_events"] += len(raw) - len(unique)
            unique["occurrence"] = unique.groupby(keys, sort=False).cumcount()
            return unique.set_index([*keys, "occurrence"])

        bids, impressions = auctions(0), auctions(1)
        unmatched = bids.loc[~bids.index.isin(impressions.index)]
        rows = pd.concat([impressions, unmatched])
        rows["impression"] = rows["event"] == 1
        rows["bid"] = rows.index.isin(bids.index)
        fields = ["region", "exchange", "slot", "bid_price"]
        rows[fields] = bids[fields].reindex(rows.index).combine_first(rows[fields])
        rows.index = rows.index.droplevel("occurrence")
        impression_ids = impressions.index.droplevel("occurrence")
        for field, event in (("click", 2), ("conversion", 3)):
            raw = values.loc[values["event"] == event]
            observed = raw.drop_duplicates(keys).set_index(keys)
            stats["duplicate_events"] += len(raw) - len(observed)
            linked = observed.loc[observed.index.isin(impression_ids)]
            stats[f"unmatched_{field}"] += len(observed) - len(linked)
            rows[field] = rows["impression"] & (
                rows.index.isin(linked.index) | rows[f"test_{field}"].astype(bool)
            )
            if event == 3:
                rows["conversion_visible_at"] = (
                    linked["timestamp"]
                    .reindex(rows.index)
                    .fillna(rows["timestamp"].where(rows[field]))
                )
        rows["reported_clicks"] = rows["test_click"].where(
            rows.index.get_level_values("test"), rows["click"].astype(int)
        )
        rows["policy_signal"] = False
        _write_partitions(directory, rows.reset_index(), SCHEMA, counts)
    for i in range(len(parts)):
        (directory / str(i)).rmdir()
    return {
        "events": dict(stats),
        "advertisers": sorted(advertisers),
        "event_types": sorted(availability),
        "gaps": list(GAPS),
        "dimensions": list(DIMENSIONS),
        "price_unit": "released CNY/CPM divided by 1000 per exposure",
    }


def _totals(rows, window_end):
    available = rows["conversion_visible_at"].isna() | (
        rows["conversion_visible_at"] < window_end
    )
    return Counter(
        {
            "n": len(rows),
            "bids": int(rows["bid"].sum()),
            "impressions": int(rows["impression"].sum()),
            "clicks": int(rows["click"].sum()),
            "reported_clicks": int(rows.loc[rows["click"], "reported_clicks"].sum()),
            "conversions": int((rows["conversion"] & available).sum()),
            "price": int(rows["paying_price"].sum()),
            "without_bid": int((rows["impression"] & ~rows["bid"]).sum()),
            "testing": int(rows["test"].sum()),
        }
    )


def _metric(counts, metric, coverage):
    if not counts["n"]:
        return None, "no_covered_observations"
    if (
        metric in ("clicks", "ctr", "cpc", "cvr")
        and "2" not in coverage
        and not counts["testing"]
    ):
        return None, "click_log_missing"
    if (
        metric in ("conversions", "cvr", "cpa")
        and "3" not in coverage
        and not counts["testing"]
    ):
        return None, "conversion_log_missing"
    if metric in ("impressions", "clicks", "conversions"):
        return counts[metric], None
    spend = counts["price"] / 1000
    if metric == "spend":
        return spend, None
    if metric == "win_rate" and (counts["without_bid"] or counts["testing"]):
        return None, "incomplete_bid_log"
    numerator, denominator, _ = _ratio_inputs(counts, metric)
    if not denominator:
        return None, "zero_denominator"
    return numerator / denominator, None


def _ratio_inputs(counts, metric):
    return {
        "win_rate": (counts["impressions"], counts["bids"], "bid"),
        "ctr": (counts["clicks"], counts["impressions"], "impression"),
        "cvr": (counts["conversions"], counts["clicks"], "clicked_impression"),
        "cpm": (counts["price"], counts["impressions"], "impression"),
        "cpc": (counts["price"] / 1000, counts["clicks"], "clicked_impression"),
        "cpa": (counts["price"] / 1000, counts["conversions"], "conversion"),
        "impressions": (counts["impressions"], None, "impression"),
        "clicks": (counts["clicks"], None, "clicked_impression"),
        "conversions": (counts["conversions"], None, "conversion"),
        "spend": (counts["price"] / 1000, None, "currency"),
    }.get(metric, (0, None, "auction_log_row"))


def _decompose(before, after):
    n0, n1 = before[None]["impressions"], after[None]["impressions"]
    if not (n0 and n1):
        return []
    groups = []
    for group in sorted((set(before) | set(after)) - {None}):
        left, right = before.get(group, Counter()), after.get(group, Counter())
        d0, d1 = left["impressions"], right["impressions"]
        w0, w1 = d0 / n0, d1 / n1
        r0 = left["clicks"] / d0 if d0 else 0
        r1 = right["clicks"] / d1 if d1 else 0
        row = {"group": group, "structure": 0.0, "within": 0.0, "entered_or_left": 0.0}
        if d0 and d1:
            row.update(
                structure=(w1 - w0) * (r0 + r1) / 2, within=(r1 - r0) * (w0 + w1) / 2
            )
        else:
            row["entered_or_left"] = w1 * r1 - w0 * r0
        groups.append(row)
    return groups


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
        raise ValueError(f"Unsupported iPinYou dimension {dimension}")
    traces = []

    def collect(frames, window, include_trace):
        totals = {None: Counter()}
        for rows in frames:
            totals[None].update(_totals(rows, window.end))
            if dimension:
                for group, items in rows.groupby(dimension, dropna=False):
                    totals.setdefault(str(group), Counter()).update(
                        _totals(items, window.end)
                    )
            if include_trace and len(traces) < trace_limit:
                selected = rows.head(trace_limit - len(traces))
                for row in selected.itertuples(index=False):
                    traces.append(
                        {
                            "bid_id": row.bid_id,
                            "timestamp": row.timestamp.isoformat(),
                            "advertiser": row.advertiser,
                            "region": row.region,
                            "exchange": row.exchange,
                            "slot": row.slot,
                            "bid": bool(row.bid),
                            "impression": bool(row.impression),
                            "click": bool(row.click),
                            "conversion": bool(
                                row.conversion
                                and row.conversion_visible_at < window.end
                            ),
                            "bid_price_cpm": int(row.bid_price),
                            "paying_price_cpm": int(row.paying_price),
                            **(
                                {"policy_adjustment_observed": True}
                                if row.policy_signal
                                else {}
                            ),
                        }
                    )
        return totals

    before, after = (
        collect(baseline_rows, baseline, False),
        collect(current_rows, current, True),
    )
    event_types = coverage["event_types"]
    groups = sorted((set(before) | set(after)) - {None})
    slices = []
    gaps = set(GAPS)
    decomposition = (
        _decompose(before, after)
        if dimension
        and "ctr" in metrics
        and "ctr" not in coverage.get("masked", ())
        and all(
            _metric(values[None], "ctr", event_types)[0] is not None
            for values in (before, after)
        )
        else []
    )
    contribution = {
        item["group"]: sum(
            abs(item[k]) for k in ("structure", "within", "entered_or_left")
        )
        for item in decomposition
    }
    groups.sort(
        key=lambda group: (
            -contribution.get(group, 0),
            -abs(
                after.get(group, Counter())["impressions"]
                - before.get(group, Counter())["impressions"]
            ),
            group,
        )
    )
    if len(groups) > 24:
        gaps.add("only_largest_24_metric_groups_returned")
    for name, values in (("baseline", before), ("current", after)):
        for group in [None, *groups[:24]]:
            counts = values.get(group, Counter())
            for metric in metrics:
                value, gap = (
                    _metric(counts, metric, event_types)
                    if metric in METRICS
                    else (None, "unsupported_metric")
                )
                if metric in coverage.get("masked", ()):
                    value, gap = None, "metric_unavailable"
                if gap:
                    gaps.add(gap)
                numerator, denominator, unit = _ratio_inputs(counts, metric)
                slices.append(
                    {
                        "metric": metric,
                        "value": value,
                        "dimensions": {
                            "window": name,
                            **({dimension: group} if group is not None else {}),
                        },
                        "reason": gap,
                        "numerator": numerator
                        if value is not None or gap == "zero_denominator"
                        else None,
                        "denominator": denominator
                        if value is not None or gap == "zero_denominator"
                        else None,
                        "unit": unit,
                    }
                )
    stats = (
        {"ctr": {"reason": "independent_sampling_not_established"}}
        if "ctr" in metrics
        else {}
    )
    if "clicks" in metrics and "clicks" not in coverage.get("masked", ()):
        for label, totals in (("current", after[None]), ("baseline", before[None])):
            if totals["testing"] == totals["impressions"] and totals["reported_clicks"]:
                clicks = totals["reported_clicks"]
                stats.setdefault("test_click_count_basis", {})[label] = {
                    "click_events": clicks,
                    "clicked_impressions": totals["clicks"],
                    "ctr": clicks / totals["impressions"],
                    "cvr": totals["conversions"] / clicks,
                    "cpc": totals["price"] / 1000 / clicks,
                }
    if "conversions" in metrics and "conversions" not in coverage.get("masked", ()):
        stats["conversion_window"] = {
            label: {
                "visible_at_cutoff": totals["conversions"],
                "maturity_verified": False,
            }
            for label, totals in (("current", after[None]), ("baseline", before[None]))
        }
    return {
        "slices": slices,
        "traces": traces,
        "decomposition": decomposition,
        "group_coverage": {"total": len(groups), "returned": min(24, len(groups))},
        "gaps": sorted(gaps),
        "statistics": stats,
        "basis": "distinct_impressions_with_binary_click_and_conversion",
    }
