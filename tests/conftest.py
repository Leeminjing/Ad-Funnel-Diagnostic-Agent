import asyncio
import os
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from psycopg import AsyncConnection, sql
from psycopg.conninfo import make_conninfo

from ad_funnel.artifacts.storage import Store


def pytest_asyncio_loop_factories(config, item):
    return {"selector": asyncio.SelectorEventLoop}


@pytest.fixture
async def empty_store():
    root = os.getenv("AD_FUNNEL_TEST_PG_DSN")
    if not root:
        pytest.skip("Set AD_FUNNEL_TEST_PG_DSN for PostgreSQL integration")
    schema = f"ad_funnel_test_{uuid4().hex}"
    async with await AsyncConnection.connect(root, autocommit=True) as conn:
        await conn.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        store = Store(make_conninfo(root, options=f"-c search_path={schema}"))
        try:
            yield store
        finally:
            await conn.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


@pytest.fixture
async def isolated_store(empty_store):
    await empty_store.migrate()
    await empty_store.migrate()
    return empty_store


@pytest.fixture
def ipinyou_snapshot(tmp_path):
    from ad_funnel.datasets import DatasetSnapshot, ObservationWindow

    raw = tmp_path / "ipinyou"
    raw.mkdir()

    def record(bid, moment, region, event):
        fields = ["0"] * (21 if event == 0 else 24)
        fields[:2] = [bid, moment]
        if event == 0:
            for index, value in {
                5: region,
                7: "2",
                11: "slot",
                18: "300",
                19: "3358",
            }.items():
                fields[index] = value
        else:
            for index, value in {
                2: str(event),
                6: region,
                8: "2",
                12: "slot",
                19: "300",
                20: "100",
                22: "3358",
            }.items():
                fields[index] = value
        return "\t".join(fields)

    first, second = "20130606100000000", "20130607100000000"
    auctions = [(f"old{i}", first, "A" if i == 0 else "B") for i in range(2)] + [
        (f"new{i}", second, "A" if i < 3 else "B") for i in range(5)
    ]
    for filename, event, records in (
        ("bid.log", 0, [*auctions, auctions[0]]),
        ("imp.log", 1, [*auctions[:-1], auctions[1]]),
        ("clk.log", 2, [auctions[1], auctions[5], auctions[5]]),
        ("conv.log", 3, [auctions[5], ("orphan", second, "B")]),
    ):
        (raw / filename).write_text(
            "".join(f"{record(*item, event)}\n" for item in records), encoding="utf-8"
        )
    start = datetime(2013, 6, 6, tzinfo=UTC)
    middle = start + timedelta(days=1)
    end = middle + timedelta(days=1)
    return (
        DatasetSnapshot.build("ipinyou", raw, tmp_path / "snapshots"),
        ObservationWindow(start=middle, end=end),
        ObservationWindow(start=start, end=middle),
    )


@pytest.fixture
def recflow_snapshot(tmp_path):
    import pandas as pd
    from pyarrow import feather

    from ad_funnel.datasets import DatasetSnapshot, ObservationWindow

    raw = tmp_path / "recflow"
    for name in ("all_stage", "realshow"):
        (raw / name).mkdir(parents=True)
    start = datetime(2024, 1, 14, tzinfo=UTC)
    for day in (start, start + timedelta(days=1)):
        timestamp = int(day.timestamp())
        candidates = pd.DataFrame(
            {
                "request_id": [timestamp] * 5,
                "video_id": range(5),
                "request_timestamp": [timestamp] * 5,
                "category_level_one": [7, 7, 7, 7, 8],
                "prerank_neg": [0, 0, 0, 0, 0],
                "coarse_neg": [1, 1, 1, 0, 0],
                "rank_pos": [0, 0, 0, 1, 1],
                "rank_neg": [0, 0, 0, 0, 0],
                "rerank_pos": [0, 0, 0, 1, 1],
                "rerank_neg" if day == start else "final_neg": [0, 1, 0, 0, 0],
                "realshow": [0, 0, 0, 1, 1],
            }
        )
        filename = f"{day.date()}.feather"
        feather.write_feather(candidates, raw / "all_stage" / filename)
        feather.write_feather(
            candidates.tail(2).assign(effective_view=[1, 0]),
            raw / "realshow" / filename,
        )
    middle = start + timedelta(days=1)
    return (
        DatasetSnapshot.build("recflow", raw, tmp_path / "snapshots"),
        ObservationWindow(start=middle, end=middle + timedelta(days=1)),
        ObservationWindow(start=start, end=middle),
    )
