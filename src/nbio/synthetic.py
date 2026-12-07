import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass
from datetime import date, timedelta

from .domain import CATALOG, PLAN_BY_ID, Campaign, Customer, History, Product, Profile, exclusion_reasons

GENERATOR_VERSION = 1
START = date(2025, 1, 1)
VALIDATION_START = date(2025, 9, 1)
TEST_START = date(2025, 11, 1)
END = date(2026, 1, 1)
DEFAULT_SEED = 2607
DEFAULT_CUSTOMERS = 1000


def canonical_bytes(value: object) -> bytes:
    return json.dumps(value, default=_date_json, ensure_ascii=True, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _date_json(value: object) -> str:
    if isinstance(value, date):
        return value.isoformat()
    raise TypeError(f"Unable to encode {type(value).__name__}")


@dataclass(frozen=True, slots=True)
class Dataset:
    seed: int
    customers: tuple[Customer, ...]
    campaigns: tuple[Campaign, ...]

    def fingerprint(self) -> str:
        data = {
            "generator_version": GENERATOR_VERSION,
            "seed": self.seed,
            "catalogue": [asdict(plan) for plan in CATALOG],
            "customers": [asdict(customer) for customer in self.customers],
            "campaigns": [asdict(campaign) for campaign in self.campaigns],
        }
        return hashlib.sha256(canonical_bytes(data)).hexdigest()

    def history_at(self, as_of: date) -> dict[str, History]:
        histories = {
            customer.id: History(owned=set(customer.initially_owned))
            for customer in self.customers
            if customer.active_from <= as_of
        }
        for campaign in self.campaigns:
            if campaign.when >= as_of:
                break
            histories[campaign.customer_id].observe(campaign)
        return histories


def _make_customer(rng: random.Random, index: int) -> Customer:
    needed = tuple(rng.sample(list(Product), k=rng.choices([2, 3, 4, 5, 6], [2, 4, 5, 3, 1])[0]))
    start, stop = rng.choices(
        [(START, VALIDATION_START), (VALIDATION_START, TEST_START), (TEST_START, END)],
        [78, 11, 11],
    )[0]
    active_from = start + timedelta(days=rng.randrange((stop - start).days))
    budget = rng.randrange(1200, 8501, 100)
    tier = rng.choices([1, 2, 3], [3, 5, 2])[0]
    owned = (rng.choice(needed),) if rng.random() < 0.26 else ()
    return Customer(f"SYN-{index:04d}", active_from, Profile(needed, budget, tier), owned)


def _campaign_schedule(rng: random.Random, customer: Customer) -> list[date]:
    days_left = (END - customer.active_from).days
    targets = min(days_left, 1 + days_left // 31 + rng.randrange(4))
    offsets = sorted(rng.sample(range(days_left), k=targets))
    return [customer.active_from + timedelta(days=offset) for offset in offsets]


def _campaign(
    rng: random.Random, customer: Customer, history: History, when: date,
    affinity: dict[Product, float], private_tier: int,
) -> Campaign | None:
    available = [p for p in CATALOG if not exclusion_reasons(p, customer.profile, history, when)]
    if not available:
        return None
    shown = rng.sample(available, k=min(len(available), rng.randint(4, 7)))
    utility = [
        affinity[plan.product]
        + 0.44 * (1 - 0.5 * abs(plan.tier - private_tier))
        - 0.20 * plan.monthly_cents / customer.profile.monthly_budget_cents
        for plan in shown
    ]
    chosen = rng.choices(shown, weights=[math.exp(3.6 * score) for score in utility])[0]
    appeal = utility[shown.index(chosen)]
    quoted = chosen.id if rng.random() < min(0.82, 0.28 + 0.34 * appeal) else None
    accepted = quoted if quoted and rng.random() < min(0.7, 0.24 + 0.38 * appeal) else None
    declined = None
    if not accepted and (others := [plan for plan in shown if plan.id != quoted]) and rng.random() < 0.24:
        declined = min(others, key=lambda plan: utility[shown.index(plan)]).id
    return Campaign(when, customer.id, tuple(plan.id for plan in shown), quoted, accepted, declined)


def generate(seed: int = DEFAULT_SEED, customer_count: int = DEFAULT_CUSTOMERS) -> Dataset:
    if not 20 <= customer_count <= 5000 or not 0 <= seed <= 2**32 - 1:
        raise ValueError("Use 20 to 5,000 synthetic customers and a nonnegative 32-bit seed.")
    rng = random.Random(seed)
    customers = tuple(_make_customer(rng, index) for index in range(1, customer_count + 1))
    campaigns = []
    for customer in customers:
        history = History(owned=set(customer.initially_owned))
        # Unobserved tastes affect the simulator only. Training sees the declared profile and events.
        affinity = {
            product: 0.75 - index / (len(customer.profile.needs) + 1) + rng.uniform(-0.25, 0.25)
            for index, product in enumerate(customer.profile.needs)
        }
        private_tier = (
            customer.profile.preferred_tier if rng.random() < 0.77 else rng.choice([1, 2, 3])
        )
        for when in _campaign_schedule(rng, customer):
            campaign = _campaign(rng, customer, history, when, affinity, private_tier)
            if campaign:
                campaigns.append(campaign)
                history.observe(campaign)
    return Dataset(seed, customers, tuple(sorted(campaigns, key=lambda row: (row.when, row.customer_id))))
