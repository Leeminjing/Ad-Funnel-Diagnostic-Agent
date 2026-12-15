import asyncio
import os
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
