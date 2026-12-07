from dataclasses import dataclass
from datetime import date
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from .domain import CATALOG, History, Plan, Product, Profile, exclusion_reasons
from .synthetic import Dataset, VALIDATION_START

ModelName = Literal["popularity", "content", "als", "hybrid"]
MODELS: tuple[ModelName, ...] = ("popularity", "content", "als", "hybrid")
FACTORS = 6
PLAN_POSITIONS = {plan.id: index for index, plan in enumerate(CATALOG)}
Vector = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class FittedModels:
    popularity: Vector
    items: Vector
    users: dict[str, Vector]


@dataclass(frozen=True, slots=True)
class Offer:
    plan: Plan
    score: float
    components: dict[str, float]


@dataclass(frozen=True, slots=True)
class Ranking:
    offers: tuple[Offer, ...]
    scores: dict[str, Offer]
    excluded: dict[str, tuple[str, ...]]
    effective_model: str
    collaborative_history: bool


def _scaled(scores: Vector) -> Vector:
    spread = float(np.ptp(scores))
    if spread < 1e-12:
        return np.full(scores.shape, 0.5)
    return (scores - scores.min()) / spread


def _factor_update(weights: Vector, other_factors: Vector) -> Vector:
    confidence = 1.0 + 8.0 * np.log1p(weights)
    gram = np.einsum("ui,ik,il->ukl", confidence, other_factors, other_factors, optimize=True)
    gram += 0.15 * np.eye(other_factors.shape[1])
    target = (confidence * (weights > 0)) @ other_factors
    return np.linalg.solve(gram, target[..., None])[..., 0]


def fit(dataset: Dataset, cutoff: date = VALIDATION_START) -> FittedModels:
    views = np.zeros(len(CATALOG))
    purchases = np.zeros(len(CATALOG))
    histories: dict[str, Vector] = {}
    for campaign in dataset.campaigns:
        if campaign.when >= cutoff:
            break
        for plan_id in campaign.shown:
            views[PLAN_POSITIONS[plan_id]] += 1
        if campaign.accepted:
            purchases[PLAN_POSITIONS[campaign.accepted]] += 1
        engaged = campaign.accepted or campaign.quoted
        if engaged:
            history = histories.setdefault(campaign.customer_id, np.zeros(len(CATALOG)))
            history[PLAN_POSITIONS[engaged]] += 4.0 if campaign.accepted else 1.0
    global_rate = float((purchases.sum() + 1) / (views.sum() + 2))
    popularity = _scaled((purchases + 16 * global_rate) / (views + 16))
    if not histories:
        return FittedModels(popularity, np.zeros((len(CATALOG), FACTORS)), {})

    customer_ids = sorted(histories)
    interactions = np.stack([histories[customer_id] for customer_id in customer_ids])
    item_factors = np.random.default_rng(dataset.seed).normal(0, 0.08, size=(len(CATALOG), FACTORS))
    for _ in range(10):
        user_factors = _factor_update(interactions, item_factors)
        item_factors = _factor_update(interactions.T, user_factors)
    user_factors = _factor_update(interactions, item_factors)
    return FittedModels(popularity.round(12), item_factors.round(12),
                        dict(zip(customer_ids, user_factors.round(12), strict=True)))


def _content_score(plan: Plan, profile: Profile, priorities: dict[Product, float]) -> float:
    preferred_tier = 1.0 - abs(plan.tier - profile.preferred_tier) / 2
    budget_fit = max(0.0, 1.0 - plan.monthly_cents / profile.monthly_budget_cents)
    return 0.52 * priorities.get(plan.product, 0.0) + 0.36 * preferred_tier + 0.12 * budget_fit


def recommend(
    models: FittedModels,
    profile: Profile,
    history: History,
    *,
    as_of: date,
    model: ModelName,
    k: int,
    customer_id: str | None = None,
) -> Ranking:
    if model not in MODELS or not 1 <= k <= len(Product):
        raise ValueError("Unsupported ranker or result count.")
    priorities = {need: 1 - index / len(profile.needs) for index, need in enumerate(profile.needs)}
    user = models.users.get(customer_id) if customer_id is not None else None
    content = np.array([_content_score(plan, profile, priorities) for plan in CATALOG])
    popularity = models.popularity
    als = _scaled(models.items @ user) if user is not None else popularity

    if model == "hybrid":
        if user is None:
            values = 0.85 * content + 0.15 * popularity
            effective = "content_popularity_fallback"
        else:
            values = 0.72 * content + 0.18 * als + 0.10 * popularity
            effective = "hybrid"
    else:
        values = {"content": content, "popularity": popularity, "als": als}[model]
        effective = "popularity_fallback" if model == "als" and user is None else model

    scores = {}
    excluded = {}
    for index, plan in enumerate(CATALOG):
        reasons = exclusion_reasons(plan, profile, history, as_of)
        if reasons:
            excluded[plan.id] = reasons
        else:
            scores[plan.id] = Offer(
                plan,
                round(float(values[index]), 8),
                {
                    "content": round(float(content[index]), 8),
                    "popularity": round(float(popularity[index]), 8),
                    **({"als": round(float(als[index]), 8)} if user is not None else {}),
                },
            )

    picked = []
    products = set()
    for offer in sorted(scores.values(), key=lambda o: (-o.score, o.plan.monthly_cents, o.plan.id)):
        if offer.plan.product in products:
            continue
        picked.append(offer)
        products.add(offer.plan.product)
        if len(picked) == k:
            break
    return Ranking(tuple(picked), scores, excluded, effective, user is not None)


def business_explanation(offer: Offer, profile: Profile) -> list[str]:
    plan = offer.plan
    tier = (
        "Matches the declared coverage tier."
        if plan.tier == profile.preferred_tier
        else "An alternative coverage tier for this product."
    )
    return [
        f"{plan.product.value.title()} is a declared need.",
        "Monthly price is within the declared budget.",
        tier,
    ]
