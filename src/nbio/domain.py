from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum


class Product(StrEnum):
    HOME = "home"
    AUTO = "auto"
    TRAVEL = "travel"
    PET = "pet"
    BIKE = "bike"
    DEVICES = "devices"


PRODUCT_NAMES = {
    Product.HOME: "Home",
    Product.AUTO: "Auto",
    Product.TRAVEL: "Travel",
    Product.PET: "Pet",
    Product.BIKE: "Bike",
    Product.DEVICES: "Devices",
}

TIERS = {1: "Essential", 2: "Plus", 3: "Complete"}
OFFER_COOLDOWN_DAYS = 21
DECLINE_COOLDOWN_DAYS = 60


@dataclass(frozen=True, slots=True)
class Plan:
    id: str
    product: Product
    tier: int
    monthly_cents: int

    @property
    def name(self) -> str:
        return f"{PRODUCT_NAMES[self.product]} {TIERS[self.tier]}"

    def as_public(self) -> dict:
        return {
            "id": self.id,
            "product": self.product,
            "name": self.name,
            "tier": TIERS[self.tier],
            "monthly_cents": self.monthly_cents,
            "currency": "EUR",
        }


CATALOG = tuple(
    Plan(f"{product.value}-{tier}", product, tier, cents)
    for product, prices in {
        Product.HOME: (950, 1650, 2650),
        Product.AUTO: (2600, 4150, 6150),
        Product.TRAVEL: (550, 1050, 1850),
        Product.PET: (800, 1700, 2900),
        Product.BIKE: (450, 900, 1500),
        Product.DEVICES: (600, 1100, 1850),
    }.items()
    for tier, cents in enumerate(prices, start=1)
)
PLAN_BY_ID = {plan.id: plan for plan in CATALOG}


@dataclass(frozen=True, slots=True)
class Profile:
    needs: tuple[Product, ...]
    monthly_budget_cents: int
    preferred_tier: int


@dataclass(frozen=True, slots=True)
class Customer:
    id: str
    active_from: date
    profile: Profile
    initially_owned: tuple[Product, ...]


@dataclass(frozen=True, slots=True)
class Campaign:
    when: date
    customer_id: str
    shown: tuple[str, ...]
    quoted: str | None = None
    accepted: str | None = None
    declined: str | None = None


@dataclass(slots=True)
class History:
    owned: set[Product] = field(default_factory=set)
    last_shown: dict[str, date] = field(default_factory=dict)
    last_declined: dict[str, date] = field(default_factory=dict)
    campaigns: int = 0

    def observe(self, campaign: Campaign) -> None:
        self.campaigns += 1
        self.last_shown.update(dict.fromkeys(campaign.shown, campaign.when))
        if campaign.declined:
            self.last_declined[campaign.declined] = campaign.when
        if campaign.accepted:
            self.owned.add(PLAN_BY_ID[campaign.accepted].product)


def _recent(last_date: date | None, as_of: date, days: int) -> bool:
    return last_date is not None and 0 <= (as_of - last_date).days < days


def exclusion_reasons(plan: Plan, profile: Profile, history: History, as_of: date) -> tuple[str, ...]:
    reasons = []
    if plan.product not in profile.needs:
        reasons.append("need_not_declared")
    if plan.product in history.owned:
        reasons.append("product_already_held")
    if plan.monthly_cents > profile.monthly_budget_cents:
        reasons.append("above_monthly_budget")
    if _recent(history.last_declined.get(plan.id), as_of, DECLINE_COOLDOWN_DAYS):
        reasons.append("declined_recently")
    if _recent(history.last_shown.get(plan.id), as_of, OFFER_COOLDOWN_DAYS):
        reasons.append("shown_recently")
    return tuple(reasons)
