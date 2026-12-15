import json
import os
from uuid import uuid4

import httpx
import pytest

from ad_funnel.artifacts.task import Report, Source, Task, TaskRequest
from ad_funnel.evaluation import Evaluation, Review
from ad_funnel.knowledge import Document, KnowledgeBase, LabeledQuery, SourceKind


class _TestVectors:
    dimensions = 3

    async def encode(self, texts, *, query=False):
        return [[1.0, 0.0, 0.0] if "点击率" in text else [0.0, 1.0, 0.0] for text in texts]


async def test_hybrid_retrieval_fuses_rankings_and_preserves_source_versions():
    requests = []
    version = "a" * 64
    old_index = f"ad-funnel-knowledge-{version}"
    active_index = old_index

    def response(request):
        nonlocal active_index
        if request.method == "GET":
            assert request.url.path == "/_alias/ad-funnel-knowledge"
            return httpx.Response(200, json={active_index: {"aliases": {}}})
        assert request.url.path == f"/{old_index}/_search"
        active_index = "ad-funnel-knowledge-" + "b" * 64
        body = json.loads(request.content)
        (ranker,) = body["query"]
        requests.append(ranker)
        identifiers = ("b", "c") if ranker == "match" else ("a", "b")
        hits = [
            {
                "_id": identifier,
                "_source": {
                    "source": f"source:{identifier}",
                    "version": "original-v3",
                    "fragment": identifier,
                },
            }
            for identifier in identifiers
        ]
        return httpx.Response(200, json={"hits": {"hits": hits}})

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(response),
        base_url="http://opensearch",
    ) as search:
        knowledge = KnowledgeBase(None, search, _TestVectors())
        results = await knowledge.search("点击率", limit=2)
        assert set(requests) == {"match", "knn"}
        assert [hit.fragment_id for hit in results] == ["b", "a"]
        assert [(hit.source, hit.version) for hit in results] == [
            ("source:b", "original-v3"),
            ("source:a", "original-v3"),
        ]
        assert {hit.corpus_version for hit in results} == {version}


@pytest.mark.integration
async def test_reviewed_conclusion_survives_a_new_source_import(isolated_store):
    indices = set()

    def response(request):
        path = request.url.path
        if request.method == "GET" and path.startswith("/_alias/"):
            return httpx.Response(404)
        if request.method == "HEAD":
            return httpx.Response(200 if path in indices else 404)
        if request.method == "PUT":
            indices.add(path)
            return httpx.Response(200)
        if path.endswith("/_bulk"):
            return httpx.Response(200, json={"errors": False})
        assert path.endswith("/_refresh")
        return httpx.Response(200)

    task_id = uuid4()
    task = Task(
        task_id=task_id,
        caller="reviewer",
        request=TaskRequest(source=Source.QUESTION, objective="Diagnose CTR", scope=("campaign",)),
    )
    await isolated_store.accept(task)
    await isolated_store.start_analysis(task_id)
    await isolated_store.save_report(
        task_id,
        Report(
            attribution=("CTR fell",),
            evidence_strength="moderate",
            recommendations=(),
            missing_data=(),
        ),
    )
    await isolated_store.archive(task_id, (), None)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(response),
        base_url="http://opensearch",
    ) as search:
        knowledge = KnowledgeBase(isolated_store, search, _TestVectors())
        cases = Evaluation(isolated_store, None, knowledge, lambda *args: None)
        review = Review(attribution=("CTR fell",), approved_conclusion="点击率受归因窗口影响")
        reviewed_version = await cases.review(task_id, "reviewer", review)
        assert await cases.review(task_id, "reviewer", review) == reviewed_version
        version = await knowledge.ingest(
            (
                Document(
                    kind=SourceKind.AD_DOCUMENT,
                    source="doc:attribution",
                    source_version="v2",
                    text="检查归因窗口",
                ),
            )
        )
        assert version != reviewed_version
        async with await isolated_store.connect() as conn:
            row = await (
                await conn.execute(
                    "SELECT manifest FROM knowledge_versions WHERE version = %s",
                    (version,),
                )
            ).fetchone()
        assert {item["source"]: item["text"] for item in row["manifest"]} == {
            f"ad-funnel-case:{task_id}": review.approved_conclusion,
            "doc:attribution": "检查归因窗口",
        }


@pytest.mark.integration
async def test_publish_retrieval_and_review_feedback(isolated_store):
    endpoint = os.getenv("AD_FUNNEL_TEST_SEARCH_URL")
    if not endpoint:
        pytest.skip("Set AD_FUNNEL_TEST_SEARCH_URL for OpenSearch integration")
    alias = f"ad-funnel-integration-{uuid4().hex}"

    class IsolatedKnowledgeBase(KnowledgeBase):
        _alias = alias

    versions = []
    async with httpx.AsyncClient(base_url=endpoint, timeout=30.0) as search:
        knowledge = IsolatedKnowledgeBase(isolated_store, search, _TestVectors())
        try:
            inputs = tuple(
                Document(
                    kind=kind,
                    source=f"source:{kind}",
                    source_version="v1",
                    text="点击率用于评估投放表现" if kind == SourceKind.AD_DOCUMENT else "护栏保护",
                )
                for kind in SourceKind
            )
            version = await knowledge.ingest(inputs)
            versions.append(version)
            assert await knowledge.ingest(tuple(reversed(inputs))) == version
            with pytest.raises(ValueError):
                await knowledge.publish(version)
            hits = await knowledge.search("点击率", limit=1, version=version)
            assert hits[0].source == "source:ad_platform_document"
            assert hits[0].version == "v1"
            labels = (LabeledQuery(query="点击率", relevance={hits[0].fragment_id: 1}),)
            evaluation = await knowledge.evaluate(version, labels, limit=1)
            assert evaluation.recall == evaluation.ndcg == 1
            await knowledge.publish(version)
            assert (await knowledge.search("点击率", limit=1)) == hits
            task_id = uuid4()
            task = Task(
                task_id=task_id,
                caller="reviewer",
                request=TaskRequest(
                    source=Source.QUESTION, objective="Investigate CTR", scope=("scope",)
                ),
            )
            await isolated_store.accept(task)
            await isolated_store.start_analysis(task_id)
            await isolated_store.save_report(
                task_id,
                Report(
                    attribution=("CTR fell",),
                    evidence_strength="moderate",
                    recommendations=("Check bidding",),
                    missing_data=(),
                ),
            )
            await isolated_store.archive(task_id, (), None)
            cases = Evaluation(isolated_store, None, knowledge, lambda *args: None)
            next_version = await cases.review(
                task_id,
                "reviewer",
                Review(attribution=("CTR fell",), approved_conclusion="转化延迟需要等待归因窗口"),
            )
            versions.append(next_version)
            assert next_version != version
            assert await knowledge.search("点击率", limit=1) == hits
            updated = await knowledge.search("转化延迟", limit=4, version=next_version)
            (review_hit,) = [hit for hit in updated if hit.source == f"ad-funnel-case:{task_id}"]
            await knowledge.evaluate(
                next_version,
                (LabeledQuery(query="转化延迟", relevance={review_hit.fragment_id: 1}),),
                limit=4,
            )
            await knowledge.publish(next_version)
            assert review_hit in await knowledge.search("转化延迟", limit=4)
        finally:
            for version in versions:
                await search.delete(f"/{alias}-{version}")
