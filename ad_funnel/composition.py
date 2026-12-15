import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import yaml
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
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
from .artifacts.task import Payload, Text
from .evaluation import Evaluation, Observability
from .gateway import Gateway, Operation, Platform
from .knowledge import KnowledgeBase, QwenEmbedding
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
async def _services(app, store, temporal, model_http, search_http, key, identity, adapters):
    observability = Observability()
    try:
        observe = observability.record
        model = DeepSeek(model_http, key, store, observe)
        gateway = Gateway(store, identity, adapters, observe)
        knowledge = KnowledgeBase(store, search_http, QwenEmbedding())
        activities = Activities(
            store,
            Orchestrator(model),
            ChainDiagnosis(model, gateway, knowledge),
            AutoResearch(model, gateway, knowledge),
            gateway,
            observe,
        )
        app.state.store = store
        app.state.temporal = temporal
        app.state.gateway = gateway
        app.state.knowledge = knowledge
        app.state.observability = observability
        app.state.evaluation = Evaluation(store, model, knowledge, observe)
        async with Worker(
            temporal,
            task_queue=TASK_QUEUE,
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
