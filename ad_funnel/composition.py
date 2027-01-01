import json
import logging
import os
from contextlib import asynccontextmanager
from hashlib import sha256
from hmac import compare_digest
from pathlib import Path
from secrets import token_urlsafe

import httpx
import yaml
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from psycopg.conninfo import conninfo_to_dict
from pydantic import AnyHttpUrl, Field
from temporalio.client import Client
from temporalio.contrib.pydantic import pydantic_data_converter
from temporalio.worker import Worker

from .agents.diagnostics import ChainDiagnosis
from .agents.model import DeepSeek
from .agents.orchestrator import Orchestrator
from .agents.research import AutoResearch
from .api import router
from .artifacts.storage import Store
from .artifacts.task import Payload, Source, Text
from .evaluation import Evaluation, Observability
from .gateway import Gateway, Operation, Platform
from .knowledge import Document, KnowledgeBase, LabeledQuery, QwenEmbedding
from .orchestration.activities import Activities
from .orchestration.workflow import TASK_QUEUE, DiagnosisWorkflow

logger = logging.getLogger(__name__)


class _ArtifactsConfig(Payload):
    postgres_dsn: Text


class _OrchestrationConfig(Payload):
    temporal_address: Text
    temporal_namespace: Text = "default"


class _KnowledgeConfig(Payload):
    opensearch_url: AnyHttpUrl


class _GatewayConfig(Payload):
    recommendation_url: AnyHttpUrl | None = None
    experiment_url: AnyHttpUrl | None = None
    engineering_url: AnyHttpUrl | None = None


class _Config(Payload):
    artifacts: _ArtifactsConfig
    orchestration: _OrchestrationConfig
    knowledge: _KnowledgeConfig
    gateway: _GatewayConfig = Field(default_factory=_GatewayConfig)


class _ContractUnavailable(RuntimeError):
    pass


class _UnboundIdentity:
    async def authenticate(self, authorization: str) -> str:
        raise _ContractUnavailable("The platform identity contract has not been supplied")

    async def authorize(self, caller: str, capability: str, scope: tuple[str, ...]) -> None:
        raise _ContractUnavailable("The platform authorization contract has not been supplied")


class _UnboundPlatform:
    def __init__(self, platform: Platform, endpoint: AnyHttpUrl | None):
        self.platform = platform
        self.endpoint = endpoint

    async def invoke(
        self, operation: Operation, payload: dict, *, operation_id: str | None
    ) -> dict:
        location = f" at {self.endpoint.host}" if self.endpoint else ""
        raise _ContractUnavailable(f"The {self.platform} platform{location} is not bound")


@asynccontextmanager
async def _services(
    app,
    store,
    temporal,
    model_http,
    search_http,
    key,
    identity,
    adapters,
    *,
    diagnosis_context=None,
    knowledge_version=None,
):
    observability = Observability()
    try:
        observe = observability.record
        model = DeepSeek(model_http, key, store, observe)
        gateway = Gateway(store, identity, adapters, observe)
        knowledge = (
            app.state.knowledge
            if diagnosis_context is not None
            else KnowledgeBase(store, search_http, QwenEmbedding())
        )
        activities = Activities(
            store,
            Orchestrator(model, diagnosis_context=diagnosis_context),
            ChainDiagnosis(
                model, gateway, knowledge, knowledge_version=knowledge_version
            ),
            AutoResearch(model, gateway, knowledge),
            gateway,
            observe,
        )
        app.state.store = store
        app.state.temporal = temporal
        app.state.gateway = gateway
        app.state.knowledge = knowledge
        app.state.model = model
        app.state.observability = observability
        app.state.evaluation = Evaluation(
            store,
            model,
            knowledge,
            observe,
            diagnosis_context=diagnosis_context,
            knowledge_version=knowledge_version,
        )
        async with Worker(
            temporal,
            task_queue=getattr(app.state, "task_queue", TASK_QUEUE),
            workflows=[DiagnosisWorkflow],
            activities=activities.registered(),
        ):
            yield
    finally:
        observability.close()


@asynccontextmanager
async def _production_services(app, store, temporal, model_http, search_http, key, config):
    adapters = {
        Platform.RECOMMENDATION: _UnboundPlatform(
            Platform.RECOMMENDATION, config.recommendation_url
        ),
        Platform.EXPERIMENT: _UnboundPlatform(Platform.EXPERIMENT, config.experiment_url),
        Platform.ENGINEERING: _UnboundPlatform(Platform.ENGINEERING, config.engineering_url),
    }
    async with _services(
        app, store, temporal, model_http, search_http, key, _UnboundIdentity(), adapters
    ):
        yield


@asynccontextmanager
async def _app_lifespan(app: FastAPI):
    raw = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    config = _Config.model_validate(raw)
    key = os.environ["DEEPSEEK_API_KEY"]
    if not key.strip():
        raise ValueError("The DeepSeek API key must be nonempty")
    store = Store(config.artifacts.postgres_dsn)
    await store.migrate()
    temporal = await Client.connect(
        config.orchestration.temporal_address,
        namespace=config.orchestration.temporal_namespace,
        data_converter=pydantic_data_converter,
    )
    async with (
        httpx.AsyncClient(timeout=90.0) as model_http,
        httpx.AsyncClient(
            base_url=str(config.knowledge.opensearch_url), timeout=30.0
        ) as search_http,
        _production_services(app, store, temporal, model_http, search_http, key, config.gateway),
    ):
        yield


app = FastAPI(lifespan=_app_lifespan)
app.include_router(router)


class _OfflineKnowledge(KnowledgeBase):
    _alias = "ad-funnel-benchmark-knowledge"
    _incorporates_reviews = False


class _OfflineIdentity:
    caller = "offline-benchmark"

    def __init__(self, scopes):
        self._scopes = frozenset(scopes)
        self.token = token_urlsafe()

    async def authenticate(self, authorization: str) -> str:
        if not compare_digest(authorization.encode(), f"Bearer {self.token}".encode()):
            raise PermissionError("Invalid offline authorization")
        return self.caller

    async def authorize(
        self, caller: str, capability: str, scope: tuple[str, ...]
    ) -> None:
        if (
            caller != self.caller
            or scope not in self._scopes
            or capability
            not in {
                f"submit:{Source.QUESTION}",
                Operation.METRIC_SLICES,
                Operation.LINK_TRACES,
                Operation.MODEL_BASELINE,
            }
        ):
            raise PermissionError("Operation is not permitted for the offline identity")


def _offline_application(workspace: Path, *, diagnosis_context, knowledge_version=None):
    from .datasets.adapters import DatasetPlatformAdapter

    contexts, queries = diagnosis_context
    identity = _OfflineIdentity(queries)
    config = _Config.model_validate(
        yaml.safe_load((workspace / "config.yaml").read_text(encoding="utf-8"))
    )
    store = Store(config.artifacts.postgres_dsn)
    dbname = conninfo_to_dict(config.artifacts.postgres_dsn).get("dbname", "")
    namespace = config.orchestration.temporal_namespace
    if not dbname.startswith("ad_funnel_benchmark_") or not namespace.startswith(
        "ad-funnel-benchmark-"
    ):
        raise ValueError(
            "Offline execution requires a dedicated benchmark database and namespace"
        )
    if any(config.gateway.model_dump().values()):
        raise ValueError("Offline execution cannot bind production platform addresses")
    adapters = {
        Platform.RECOMMENDATION: DatasetPlatformAdapter(
            queries,
            frozenset({Operation.METRIC_SLICES, Operation.MODEL_BASELINE}),
        ),
        Platform.ENGINEERING: DatasetPlatformAdapter(
            queries, frozenset({Operation.LINK_TRACES})
        ),
    }

    @asynccontextmanager
    async def lifespan(offline_app):
        key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if not key:
            raise ValueError("DEEPSEEK_API_KEY is required for model diagnosis")
        await store.migrate()
        temporal = await Client.connect(
            config.orchestration.temporal_address,
            namespace=namespace,
            data_converter=pydantic_data_converter,
        )
        async with (
            # Full offline evidence can take longer to decode than a short online
            # request. Keep the read timeout below the five-minute activity limit.
            httpx.AsyncClient(timeout=httpx.Timeout(90.0, read=240.0)) as model_http,
            httpx.AsyncClient(
                base_url=str(config.knowledge.opensearch_url), timeout=30.0
            ) as search_http,
        ):
            knowledge = _OfflineKnowledge(store, search_http, QwenEmbedding())
            version = knowledge_version
            if version is None:
                data = Path("benchmarks") / "knowledge"
                documents = tuple(
                    Document.model_validate_json(line)
                    for line in (data / "corpus.jsonl")
                    .read_text(encoding="utf-8")
                    .splitlines()
                )
                documents_by_version = {item.source_version: item for item in documents}
                labels = tuple(
                    LabeledQuery(
                        query=label["query"],
                        relevance={
                            knowledge._fragment_id(
                                documents_by_version[identifier], 0
                            ): 1
                            for identifier in label["documents"]
                        },
                    )
                    for line in (data / "queries.jsonl")
                    .read_text(encoding="utf-8")
                    .splitlines()
                    for label in (json.loads(line),)
                )
                version = await knowledge.ingest(documents)
                retrieval = await knowledge.evaluate(version, labels, limit=5)
                offline_app.state.retrieval = retrieval.model_dump(mode="json")
            else:
                async with await store.connect() as conn:
                    check = await conn.execute(
                        "SELECT retrieval_evaluation FROM knowledge_versions WHERE version = %s",
                        (version,),
                    )
                    row = await check.fetchone()
                if not row or not row["retrieval_evaluation"]:
                    raise ValueError(
                        "The frozen benchmark knowledge version is unavailable"
                    )
                offline_app.state.retrieval = row["retrieval_evaluation"]
            offline_app.state.knowledge_version = version
            offline_app.state.knowledge = knowledge
            async with _services(
                offline_app,
                store,
                temporal,
                model_http,
                search_http,
                key,
                identity,
                adapters,
                diagnosis_context=contexts,
                knowledge_version=version,
            ):
                yield

    offline = FastAPI(lifespan=lifespan, exception_handlers=app.exception_handlers)
    offline.include_router(router)
    offline.state.store = store
    offline.state.authorization = f"Bearer {identity.token}"
    queue_id = sha256(
        json.dumps(
            [
                (scope, query.snapshot.version, query.current.model_dump(mode="json"))
                for scope, query in sorted(queries.items())
            ],
            sort_keys=True,
        ).encode()
    ).hexdigest()[:24]
    offline.state.task_queue = f"{TASK_QUEUE}-benchmark-{queue_id}"
    return offline


@app.exception_handler(PermissionError)
async def _forbidden(request: Request, error: PermissionError):
    return JSONResponse({"detail": "Access denied"}, status_code=403)


@app.exception_handler(LookupError)
async def _missing(request: Request, error: LookupError):
    if type(error) is not LookupError:
        raise error
    return JSONResponse({"detail": str(error)}, status_code=404)


@app.exception_handler(ValueError)
async def _invalid(request: Request, error: ValueError):
    logger.info("Invalid request at %s", request.url.path, exc_info=error)
    return JSONResponse(
        {"detail": "Request does not match the current state or supported input"}, status_code=409
    )


@app.exception_handler(_ContractUnavailable)
async def _unavailable(request: Request, error: _ContractUnavailable):
    logger.error("Unavailable dependency at %s: %s", request.url.path, error)
    return JSONResponse(
        {"detail": "The required platform contract is unavailable"}, status_code=503
    )
