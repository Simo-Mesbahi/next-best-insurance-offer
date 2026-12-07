import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date

from .domain import CATALOG, PLAN_BY_ID, History, exclusion_reasons
from .ranking import MODELS, FittedModels, ModelName, Ranking, fit, recommend
from .synthetic import END, START, TEST_START, VALIDATION_START, Dataset

K = 3
PROTOCOL = "temporal_acceptance_v1"


@dataclass(slots=True)
class Totals:
    cases: int = 0
    hits: int = 0
    product_hits: int = 0
    reciprocal_rank: float = 0.0
    discounted_gain: float = 0.0
    returned: int = 0
    violations: int = 0
    plans: set[str] = field(default_factory=set)

    def add(self, ranking: Ranking, target: str, invalid: int) -> None:
        ids = [offer.plan.id for offer in ranking.offers]
        target_product = PLAN_BY_ID[target].product
        self.cases += 1
        self.returned += len(ids)
        self.violations += invalid
        self.plans.update(ids)
        self.product_hits += any(offer.plan.product == target_product for offer in ranking.offers)
        if target in ids:
            position = ids.index(target) + 1
            self.hits += 1
            self.reciprocal_rank += 1 / position
            self.discounted_gain += 1 / math.log2(position + 1)

    def report(self, k: int) -> dict:
        if self.cases:
            metrics = {
                "precision_at_k": round(self.hits / (k * self.cases), 6),
                "recall_at_k": round(self.hits / self.cases, 6),
                "map_at_k": round(self.reciprocal_rank / self.cases, 6),
                "ndcg_at_k": round(self.discounted_gain / self.cases, 6),
                "product_hit_at_k": round(self.product_hits / self.cases, 6),
                "mean_products_per_list": round(self.returned / self.cases, 6),
            }
        else:
            metrics = dict.fromkeys(("precision_at_k", "recall_at_k", "map_at_k", "ndcg_at_k",
                                     "product_hit_at_k", "mean_products_per_list"))
        return {
            "cases": self.cases,
            **metrics,
            "catalogue_coverage": round(len(self.plans) / len(CATALOG), 6),
            "recommendations": self.returned,
            "eligibility_violations": self.violations,
        }


def evaluate_window(dataset: Dataset, models: FittedModels, start: date, stop: date,
                    k: int = K) -> dict[str, dict]:
    if not VALIDATION_START <= start < stop <= END:
        raise ValueError("Evaluation must follow the training window.")
    customers = {customer.id: customer for customer in dataset.customers}
    histories = defaultdict(History)
    for customer in dataset.customers:
        histories[customer.id] = History(owned=set(customer.initially_owned))

    totals = {model: {cohort: Totals() for cohort in ("all", "cold", "warm")} for model in MODELS}
    for campaign in dataset.campaigns:
        if campaign.when >= stop:
            break
        history = histories[campaign.customer_id]
        if campaign.when >= start and campaign.accepted:
            profile = customers[campaign.customer_id].profile
            target = campaign.accepted
            if exclusion_reasons(PLAN_BY_ID[target], profile, history, campaign.when):
                raise ValueError(f"Observed target {target} violates its as-of eligibility.")
            cohort = "warm" if campaign.customer_id in models.users else "cold"
            for model in MODELS:
                ranking = recommend(models, profile, history, as_of=campaign.when,
                                    model=model, k=k, customer_id=campaign.customer_id)
                invalid = sum(bool(exclusion_reasons(offer.plan, profile, history, campaign.when))
                              for offer in ranking.offers)
                totals[model]["all"].add(ranking, target, invalid)
                totals[model][cohort].add(ranking, target, invalid)
        history.observe(campaign)
    return {model: {cohort: item.report(k) for cohort, item in values.items()}
            for model, values in totals.items()}


def select_model(validation: dict[str, dict]) -> ModelName:
    if any(validation[model]["all"]["eligibility_violations"] for model in MODELS):
        raise ValueError("The benchmark recorded ineligible recommendations.")
    if not validation["popularity"]["all"]["cases"]:
        raise ValueError("The validation window has no observed acceptances.")
    # MODELS lists simpler rankers first, so exact ties have a stable interpretation.
    return max(MODELS, key=lambda model: validation[model]["all"]["ndcg_at_k"])


def benchmark(dataset: Dataset) -> tuple[FittedModels, dict]:
    fitted = fit(dataset)
    validation = evaluate_window(dataset, fitted, VALIDATION_START, TEST_START)
    selected = select_model(validation)
    test = evaluate_window(dataset, fitted, TEST_START, END)
    if not test["popularity"]["all"]["cases"]:
        raise ValueError("The test window has no observed acceptances.")
    if any(test[model]["all"]["eligibility_violations"] for model in MODELS):
        raise ValueError("The held-out benchmark recorded ineligible recommendations.")
    training = [row for row in dataset.campaigns if row.when < VALIDATION_START]
    return fitted, {
        "protocol": PROTOCOL,
        "k": K,
        "default_model": selected,
        "selection_metric": "Validation NDCG@3",
        "seed": dataset.seed,
        "dataset_sha256": dataset.fingerprint(),
        "synthetic_customers": len(dataset.customers),
        "campaigns": len(dataset.campaigns),
        "impressions": sum(len(row.shown) for row in dataset.campaigns),
        "plans": len(CATALOG),
        "accepted_offers": sum(bool(row.accepted) for row in dataset.campaigns),
        "training_campaigns": len(training),
        "collaborative_profiles": len(fitted.users),
        "windows": {
            "train": [START.isoformat(), VALIDATION_START.isoformat()],
            "validation": [VALIDATION_START.isoformat(), TEST_START.isoformat()],
            "test": [TEST_START.isoformat(), END.isoformat()],
        },
        "validation": validation,
        "test": test,
    }
