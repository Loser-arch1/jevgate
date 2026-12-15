"""Serve the offline decision gateway through a small FastAPI application."""

from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StringConstraints, model_validator

from benchmarks.dataset import ROUTE_LABELS, VERIFY_LABELS, load_cases
from benchmarks.models import fit_offline_models
from jevgate.costs import estimate_system2_tokens
from jevgate.gateway import DecisionGateway


_STATIC = Path(__file__).resolve().with_name("static")


class DecisionInput(BaseModel):
    kind: Literal["choice", "verify"] = "choice"
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
    evidence: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=8000)] | None = None
    threshold: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)] | None = None

    @model_validator(mode="after")
    def require_evidence_for_verify(self):
        if self.kind == "verify" and self.evidence is None:
            raise ValueError("Verify requires evidence.")
        return self


class DecisionPayload(BaseModel):
    value: str | bool
    probabilities: dict[str, float]
    confidence: float
    latency_ms: float
    logits: dict[str, float]


class SimulatedCost(BaseModel):
    baseline_tokens: int
    used_tokens: int
    saved_tokens: int
    savings_ratio: float


class DecisionResponse(BaseModel):
    kind: Literal["choice", "verify"]
    system1: DecisionPayload
    system2: DecisionPayload | None
    final: DecisionPayload
    threshold: float
    escalated: bool
    latency_ms: float
    cost: SimulatedCost


@asynccontextmanager
async def _lifespan(application: FastAPI):
    application.state.gateway = fit_offline_models(load_cases()).gateway()
    yield


app = FastAPI(
    title="jevgate",
    description="Offline tool routing and evidence verification with a simulated System 2.",
    lifespan=_lifespan,
    docs_url=None,
    redoc_url=None,
)
app.mount("/static", StaticFiles(directory=_STATIC), name="static")


@app.get("/", include_in_schema=False)
def homepage() -> FileResponse:
    return FileResponse(_STATIC / "index.html")


@app.post("/api/decisions", response_model=DecisionResponse)
def decide(payload: DecisionInput, request: Request) -> DecisionResponse:
    gateway: DecisionGateway = request.app.state.gateway
    if payload.kind == "choice":
        routed = gateway.choice(payload.text, ROUTE_LABELS, threshold=payload.threshold)
        baseline = estimate_system2_tokens(payload.text, ROUTE_LABELS)
    else:
        evidence = payload.evidence or ""
        routed = gateway.verify(payload.text, evidence=evidence, threshold=payload.threshold)
        baseline = estimate_system2_tokens(payload.text, VERIFY_LABELS, evidence)

    used = baseline if routed.escalated else 0
    return DecisionResponse(
        kind=payload.kind,
        system1=DecisionPayload(**asdict(routed.system1)),
        system2=DecisionPayload(**asdict(routed.system2)) if routed.system2 is not None else None,
        final=DecisionPayload(**asdict(routed.decision)),
        threshold=routed.threshold,
        escalated=routed.escalated,
        latency_ms=routed.latency_ms,
        cost=SimulatedCost(
            baseline_tokens=baseline,
            used_tokens=used,
            saved_tokens=baseline - used,
            savings_ratio=(baseline - used) / baseline,
        ),
    )
