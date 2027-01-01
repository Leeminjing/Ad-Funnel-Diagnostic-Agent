import asyncio
import hashlib
import json
import math
import re
from enum import StrEnum
from threading import Lock

import httpx
from psycopg.types.json import Jsonb
from pydantic import Field

from .artifacts.storage import Store
from .artifacts.task import KnowledgeCitation, Payload, Text

CASE_REVIEW_SOURCE_PREFIX = "ad-funnel-case:"


class SourceKind(StrEnum):
    AD_DOCUMENT = "ad_platform_document"
    CASE = "case"
    LITERATURE = "literature"
    RETROSPECTIVE = "retrospective"


class Document(Payload):
    kind: SourceKind
    source: Text
    source_version: Text
    text: Text


class LabeledQuery(Payload):
    query: Text
    relevance: dict[Text, int] = Field(min_length=1)


class RetrievalEvaluation(Payload):
    limit: int = Field(gt=0)
    queries: int = Field(gt=0)
    recall: float
    ndcg: float


def _discounted_gain(grades: list[int]) -> float:
    return sum(grade / math.log2(rank + 1) for rank, grade in enumerate(grades, 1))


class QwenEmbedding:
    _name = "Qwen/Qwen3-Embedding-4B"
    dimensions = 2560

    def __init__(self):
        self._lock = Lock()
        self._model = None

    async def encode(self, texts: list[str], *, query: bool = False) -> list[list[float]]:
        return await asyncio.to_thread(self._encode, texts, query)

    def _encode(self, texts: list[str], query: bool) -> list[list[float]]:
        from sentence_transformers import SentenceTransformer

        with self._lock:
            if self._model is None:
                self._model = SentenceTransformer(self._name)
            kwargs = {"prompt_name": "query"} if query else {}
            vectors = self._model.encode(texts, normalize_embeddings=True, **kwargs)
            return vectors.tolist()


class KnowledgeBase:
    _alias = "ad-funnel-knowledge"
    _incorporates_reviews = True

    def __init__(self, store: Store, search: httpx.AsyncClient, embedding: QwenEmbedding):
        self._store = store
        self._search = search
        self._embedding = embedding

    def _index(self, version: str) -> str:
        if re.fullmatch("[a-f0-9]{64}", version) is None:
            raise ValueError("Invalid knowledge version")
        return f"{self._alias}-{version}"

    @staticmethod
    def _fragment_id(document: Document, number: int) -> str:
        return hashlib.sha256(
            json.dumps(
                [document.kind, document.source, document.source_version, number],
                ensure_ascii=False,
            ).encode()
        ).hexdigest()

    async def ingest(
        self, documents: tuple[Document, ...], *, findings: tuple[Document, ...] = ()
    ) -> str:
        unique = {}
        for item in documents:
            if item.source.startswith(CASE_REVIEW_SOURCE_PREFIX):
                raise ValueError(
                    "Reviewed case sources must arrive through approved review"
                )
            key = (item.kind, item.source, item.source_version)
            if key in unique and unique[key] != item:
                raise ValueError("A source version has conflicting inputs")
            unique[key] = item
        previously_received = ()
        if self._incorporates_reviews:
            async with await self._store.connect() as conn:
                previously_received = await (
                    await conn.execute(
                        """SELECT DISTINCT entry
                        FROM knowledge_versions, LATERAL jsonb_array_elements(manifest) AS corpus(entry)
                        WHERE entry->>'kind' = 'case' AND entry->>'source_version' = 'review'
                        AND starts_with(entry->>'source', %s)""",
                        (CASE_REVIEW_SOURCE_PREFIX,),
                    )
                ).fetchall()
        elif findings:
            raise ValueError("Benchmark knowledge accepts only its curated corpus")
        approved = (
            Document.model_validate(row["entry"]) for row in previously_received
        )
        for finding in (*approved, *findings):
            unique[(finding.kind, finding.source, finding.source_version)] = finding
        if not unique:
            raise ValueError("A corpus requires at least one document")
        manifest = [item.model_dump(mode="json") for _, item in sorted(unique.items())]
        version = hashlib.sha256(
            json.dumps(manifest, sort_keys=True).encode()
        ).hexdigest()
        index = self._index(version)
        async with await self._store.connect() as conn:
            await conn.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (version,)
            )
            exists = await (
                await conn.execute(
                    "SELECT version FROM knowledge_versions WHERE version = %s",
                    (version,),
                )
            ).fetchone()
            status = await self._search.head(f"/{index}")
            if exists and status.is_success:
                return version
            if status.status_code == 404:
                creation = await self._search.put(
                    f"/{index}",
                    json={
                        "settings": {"index.knn": True},
                        "mappings": {
                            "properties": {
                                "fragment": {"type": "text", "analyzer": "cjk"},
                                "source": {"type": "keyword"},
                                "version": {"type": "keyword"},
                                "embedding": {
                                    "type": "knn_vector",
                                    "dimension": self._embedding.dimensions,
                                    "method": {
                                        "name": "hnsw",
                                        "engine": "faiss",
                                        "space_type": "cosinesimil",
                                    },
                                },
                            }
                        },
                    },
                )
                creation.raise_for_status()
            else:
                status.raise_for_status()
            await conn.execute(
                """INSERT INTO knowledge_versions (version, manifest) VALUES (%s, %s)
                ON CONFLICT (version) DO UPDATE SET retrieval_evaluation = NULL""",
                (version, Jsonb(manifest)),
            )
            for document in unique.values():
                await self._index_document(conn, version, index, document)
            (await self._search.post(f"/{index}/_refresh")).raise_for_status()
        return version

    async def _index_document(
        self, conn, version: str, index: str, document: Document
    ) -> None:
        text = re.sub(r"\s+", " ", document.text).strip()
        fragments = [
            text[position : position + 1500] for position in range(0, len(text), 1400)
        ]
        for start in range(0, len(fragments), 16):
            batch = fragments[start : start + 16]
            vectors = await self._embedding.encode(batch)
            lines = []
            for number, (fragment, vector) in enumerate(
                zip(batch, vectors, strict=True), start
            ):
                identifier = self._fragment_id(document, number)
                await conn.execute(
                    """INSERT INTO knowledge_fragments VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT DO NOTHING""",
                    (
                        version,
                        identifier,
                        document.kind,
                        document.source,
                        document.source_version,
                        fragment,
                    ),
                )
                lines.extend(
                    (
                        json.dumps({"index": {"_id": identifier}}),
                        json.dumps(
                            {
                                "fragment": fragment,
                                "source": document.source,
                                "version": document.source_version,
                                "embedding": vector,
                            }
                        ),
                    )
                )
            response = await self._search.post(
                f"/{index}/_bulk",
                content="\n".join(lines) + "\n",
                headers={"Content-Type": "application/x-ndjson"},
            )
            response.raise_for_status()
            if response.json()["errors"]:
                raise RuntimeError("OpenSearch rejected part of the knowledge corpus")

    async def search(
        self,
        query: str,
        *,
        limit: int,
        version: str | None = None,
    ) -> tuple[KnowledgeCitation, ...]:
        if limit <= 0:
            raise ValueError("Search limit must be positive")
        index = self._index(version) if version else await self._published_index()
        if index is None:
            return ()
        (vector,) = await self._embedding.encode([query], query=True)
        searches = [
            {"match": {"fragment": query}},
            {"knn": {"embedding": {"vector": vector, "k": 2 * limit}}},
        ]
        responses = await asyncio.gather(
            *(
                self._search.post(
                    f"/{index}/_search",
                    json={
                        "size": 2 * limit,
                        "query": clause,
                        "_source": ["source", "version", "fragment"],
                    },
                )
                for clause in searches
            )
        )
        scores = {}
        hits = {}
        for response in responses:
            response.raise_for_status()
            for rank, hit in enumerate(response.json()["hits"]["hits"], 1):
                identifier = hit["_id"]
                hits[identifier] = hit["_source"]
                scores[identifier] = scores.get(identifier, 0) + 1 / (60 + rank)
        ranked = sorted(scores, key=lambda identifier: (-scores[identifier], identifier))
        return tuple(
            KnowledgeCitation(
                fragment_id=identifier,
                corpus_version=index.removeprefix(f"{self._alias}-"),
                **hits[identifier],
            )
            for identifier in ranked[:limit]
        )

    async def evaluate(
        self, version: str, queries: tuple[LabeledQuery, ...], *, limit: int
    ) -> RetrievalEvaluation:
        if not queries:
            raise ValueError("Retrieval evaluation requires labeled queries")
        recalls, gains = [], []
        for label in queries:
            relevant = {
                identifier: grade for identifier, grade in label.relevance.items() if grade > 0
            }
            if not relevant or len(relevant) != sum(
                grade != 0 for grade in label.relevance.values()
            ):
                raise ValueError(
                    "Relevance grades must be nonnegative with at least one positive grade"
                )
            hits = await self.search(label.query, limit=limit, version=version)
            observed = [relevant.get(hit.fragment_id, 0) for hit in hits]
            ideal = sorted(relevant.values(), reverse=True)[:limit]
            recalls.append(sum(grade > 0 for grade in observed) / len(relevant))
            gains.append(_discounted_gain(observed) / _discounted_gain(ideal))
        result = RetrievalEvaluation(
            limit=limit,
            queries=len(queries),
            recall=sum(recalls) / len(recalls),
            ndcg=sum(gains) / len(gains),
        )
        async with await self._store.connect() as conn:
            updated = await conn.execute(
                "UPDATE knowledge_versions SET retrieval_evaluation = %s WHERE version = %s",
                (Jsonb(result.model_dump(mode="json")), version),
            )
            if not updated.rowcount:
                raise LookupError("Knowledge version does not exist")
        return result

    async def publish(self, version: str) -> None:
        index = self._index(version)
        async with await self._store.connect() as conn:
            await conn.execute("SELECT pg_advisory_xact_lock(1937308418)")
            row = await (
                await conn.execute(
                    "SELECT retrieval_evaluation FROM knowledge_versions WHERE version = %s",
                    (version,),
                )
            ).fetchone()
            if row is None or row["retrieval_evaluation"] is None:
                raise ValueError("Publication requires evaluated retrieval results for the version")
            current = await self._published_index()
            if current == index:
                return
            actions = [{"add": {"index": index, "alias": self._alias}}]
            if current:
                actions.insert(0, {"remove": {"index": current, "alias": self._alias}})
            (await self._search.post("/_aliases", json={"actions": actions})).raise_for_status()

    async def _published_index(self) -> str | None:
        aliases = await self._search.get(f"/_alias/{self._alias}")
        if aliases.status_code == 404:
            return None
        aliases.raise_for_status()
        (index,) = aliases.json()
        return index

    async def incorporate_reviews(self, findings: tuple[Document, ...]) -> str:
        current = await self._published_index()
        documents = ()
        if current:
            async with await self._store.connect() as conn:
                manifest = await (
                    await conn.execute(
                        "SELECT manifest FROM knowledge_versions WHERE version = %s",
                        (current.removeprefix(f"{self._alias}-"),),
                    )
                ).fetchone()
                documents = tuple(
                    Document.model_validate(item)
                    for item in manifest["manifest"]
                    if not item["source"].startswith(CASE_REVIEW_SOURCE_PREFIX)
                )
        return await self.ingest(documents, findings=findings)
