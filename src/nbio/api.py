from collections import Counter
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, model_validator
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from . import __version__
from .artifact import DEFAULT_ARTIFACT, Release, load_release
from .domain import CATALOG, PLAN_BY_ID, TIERS, History, Product, Profile
from .ranking import ModelName, Offer, Ranking, business_explanation, recommend
from .synthetic import END

STATIC = Path(__file__).with_name("static")
MAX_REQUEST_BYTES = 64 * 1024
MAX_BATCH_SIZE = 20
ROUTES = {"/recommend", "/recommend-batch", "/explain", "/catalog", "/evaluation", "/demo/customers"}
CustomerId = Annotated[str, Field(pattern=r"^SYN-[0-9]{4}$")]


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ProfileInput(Input):
    needs: list[Product] = Field(min_length=1, max_length=len(Product),
                                 description="Declared needs in priority order.")
    monthly_budget_cents: int = Field(strict=True, ge=100, le=50_000)
    preferred_tier: int = Field(strict=True, ge=1, le=3)
    held_products: list[Product] = Field(default_factory=list, max_length=len(Product))

    @model_validator(mode="after")
    def unique_products(self):
        if len(set(self.needs)) != len(self.needs) or len(set(self.held_products)) != len(self.held_products):
            raise ValueError("Needs and held products must each contain unique products.")
        return self


class RecommendationInput(Input):
    customer_id: CustomerId | None = None
    profile: ProfileInput | None = None
    model: ModelName | None = None
    k: int = Field(default=3, strict=True, ge=1, le=len(Product))

    @model_validator(mode="after")
    def one_profile_source(self):
        if (self.customer_id is None) == (self.profile is None):
            raise ValueError("Provide exactly one of customer_id or profile.")
        return self


class BatchInput(Input):
    requests: list[RecommendationInput] = Field(min_length=1, max_length=MAX_BATCH_SIZE)


class ExplainInput(RecommendationInput):
    plan_id: str = Field(pattern=r"^[a-z]{3,12}-[1-3]$")


class PlanOutput(BaseModel):
    id: str
    product: Product
    name: str
    tier: Literal["Essential", "Plus", "Complete"]
    monthly_cents: int
    currency: Literal["EUR"]


class OfferOutput(PlanOutput):
    rank: int | None
    score: float
    score_components: dict[str, float]
    reasons: list[str]


class RecommendationOutput(BaseModel):
    customer_id: CustomerId | None
    as_of: date
    release_id: str
    requested_model: ModelName
    effective_model: str
    collaborative_history: bool
    eligible_plans: int
    exclusions: dict[str, int]
    offers: list[OfferOutput]


class BatchItem(BaseModel):
    status: Literal["ok", "unknown_customer"]
    recommendation: RecommendationOutput | None = None


class ExplanationOutput(BaseModel):
    plan: PlanOutput
    status: Literal["recommended", "eligible_alternative", "excluded"]
    reason_codes: list[str]
    offer: OfferOutput | None
    effective_model: str


class DemoProfile(BaseModel):
    id: CustomerId
    needs: list[Product]
    monthly_budget_cents: int
    preferred_tier: str
    held_products: list[Product]
    observed_campaigns: int
    collaborative_history: bool


class RequestGuard:
    def __init__(self, app: ASGIApp, counts: Counter, lock: Lock):
        self.app, self.counts, self.lock = app, counts, lock

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = scope["path"]

        async def measured_send(message: Message):
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers["X-Content-Type-Options"] = "nosniff"
                if path in ROUTES:
                    headers["Cache-Control"] = "no-store"
                    with self.lock:
                        self.counts[(path, message["status"])] += 1
                if path == "/":
                    headers["Content-Security-Policy"] = (
                        "default-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
                    )
            await send(message)

        if path not in {"/recommend", "/recommend-batch", "/explain"} or scope["method"] != "POST":
            await self.app(scope, receive, measured_send)
            return

        content_length = Headers(scope=scope).get("content-length")
        if content_length is not None and (not content_length.isascii() or not content_length.isdecimal()):
            await JSONResponse({"detail": "Invalid Content-Length."}, status_code=400)(scope, receive, measured_send)
            return
        if content_length is not None and (len(content_length) > 8 or int(content_length) > MAX_REQUEST_BYTES):
            await JSONResponse({"detail": "Request exceeds 64 KiB."}, status_code=413)(scope, receive, measured_send)
            return

        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            piece = message.get("body", b"")
            if len(body) + len(piece) > MAX_REQUEST_BYTES:
                await JSONResponse({"detail": "Request exceeds 64 KiB."}, status_code=413)(scope, receive, measured_send)
                return
            body.extend(piece)
            if not message.get("more_body", False):
                break

        delivered = False

        async def replay() -> Message:
            nonlocal delivered
            if delivered:
                return await receive()
            delivered = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        await self.app(scope, replay, measured_send)


class Service:
    def __init__(self, release: Release):
        self.release = release
        self.customers = {customer.id: customer for customer in release.dataset.customers}
        self.histories = release.dataset.history_at(END)
        self.default: ModelName = release.report["default_model"]

    def rank(self, query: RecommendationInput) -> tuple[ModelName, Profile, Ranking]:
        if query.profile is not None:
            incoming = query.profile
            profile = Profile(tuple(incoming.needs), incoming.monthly_budget_cents, incoming.preferred_tier)
            history = History(owned=set(incoming.held_products))
        else:
            customer = self.customers.get(query.customer_id)
            if customer is None:
                raise HTTPException(404, "Unknown synthetic customer.")
            profile = customer.profile
            history = self.histories[customer.id]
        model = query.model or self.default
        ranking = recommend(self.release.fitted, profile, history, as_of=END, model=model,
                            k=query.k, customer_id=query.customer_id)
        return model, profile, ranking

    def recommend(self, query: RecommendationInput) -> RecommendationOutput:
        model, profile, ranking = self.rank(query)
        exclusions = Counter(code for reasons in ranking.excluded.values() for code in reasons)
        return RecommendationOutput(
            customer_id=query.customer_id, as_of=END, release_id=self.release.id,
            requested_model=model, effective_model=ranking.effective_model,
            collaborative_history=ranking.collaborative_history, eligible_plans=len(ranking.scores),
            exclusions=dict(exclusions),
            offers=[offer_view(offer, profile, position) for position, offer in enumerate(ranking.offers, 1)],
        )

    def demo_profiles(self) -> list[DemoProfile]:
        examples = []
        seen = Counter()
        for customer in self.release.dataset.customers:
            history = self.histories[customer.id]
            fitted = customer.id in self.release.fitted.users
            if seen[fitted] >= 4:
                continue
            ranking = recommend(self.release.fitted, customer.profile, history, as_of=END,
                                model=self.default, k=3, customer_id=customer.id)
            if len(ranking.offers) < 2:
                continue
            seen[fitted] += 1
            examples.append(DemoProfile(
                id=customer.id,
                needs=list(customer.profile.needs),
                monthly_budget_cents=customer.profile.monthly_budget_cents,
                preferred_tier=TIERS[customer.profile.preferred_tier],
                held_products=sorted(history.owned),
                observed_campaigns=history.campaigns,
                collaborative_history=fitted,
            ))
            if len(examples) == 8:
                break
        return examples


def offer_view(offer: Offer, profile: Profile, rank: int | None) -> OfferOutput:
    return OfferOutput(**offer.plan.as_public(), rank=rank, score=offer.score,
                       score_components=offer.components, reasons=business_explanation(offer, profile))


def create_app(artifact_path: Path = DEFAULT_ARTIFACT) -> FastAPI:
    request_counts: Counter = Counter()
    lock = Lock()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        release = await run_in_threadpool(load_release, artifact_path)
        app.state.service = Service(release)
        app.state.demo_profiles = app.state.service.demo_profiles()
        yield

    app = FastAPI(title="Next Best Insurance Offer", version=__version__, lifespan=lifespan,
                  description="Explainable product and plan ranking on a versioned synthetic dataset.")
    app.add_middleware(RequestGuard, counts=request_counts, lock=lock)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(STATIC / "index.html")

    @app.get("/health")
    def health(request: Request):
        service: Service = request.app.state.service
        return {"status": "ready", "version": __version__, "release_id": service.release.id,
                "as_of": END, "dataset": "synthetic", "default_model": service.default}

    @app.get("/catalog", response_model=list[PlanOutput])
    def catalog():
        return [plan.as_public() for plan in CATALOG]

    @app.get("/demo/customers", response_model=list[DemoProfile])
    def demo_customers(request: Request):
        return request.app.state.demo_profiles

    @app.get("/evaluation")
    def evaluation(request: Request):
        return request.app.state.service.release.report

    @app.post("/recommend", response_model=RecommendationOutput)
    def rank_offers(query: RecommendationInput, request: Request):
        return request.app.state.service.recommend(query)

    @app.post("/recommend-batch", response_model=list[BatchItem])
    def rank_batch(batch: BatchInput, request: Request):
        service: Service = request.app.state.service
        return [
            BatchItem(status="unknown_customer")
            if query.customer_id is not None and query.customer_id not in service.customers
            else BatchItem(status="ok", recommendation=service.recommend(query))
            for query in batch.requests
        ]

    @app.post("/explain", response_model=ExplanationOutput)
    def explain(query: ExplainInput, request: Request):
        service: Service = request.app.state.service
        plan = PLAN_BY_ID.get(query.plan_id)
        if plan is None:
            raise HTTPException(404, "Unknown synthetic plan.")
        _, profile, ranking = service.rank(query)
        offer = ranking.scores.get(plan.id)
        if offer is None:
            return ExplanationOutput(plan=PlanOutput(**plan.as_public()), status="excluded",
                                     reason_codes=list(ranking.excluded[plan.id]), offer=None,
                                     effective_model=ranking.effective_model)
        rank = next((index for index, item in enumerate(ranking.offers, 1) if item.plan.id == plan.id), None)
        return ExplanationOutput(plan=PlanOutput(**plan.as_public()),
                                 status="recommended" if rank is not None else "eligible_alternative",
                                 reason_codes=[], offer=offer_view(offer, profile, rank),
                                 effective_model=ranking.effective_model)

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics():
        with lock:
            observed = sorted(request_counts.items())
        lines = ["# HELP nbio_http_requests_total API responses in this process.",
                 "# TYPE nbio_http_requests_total counter"]
        for (path, status), count in observed:
            lines.append(f'nbio_http_requests_total{{route="{path}",status="{status}"}} {count}')
        return PlainTextResponse("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")

    return app
