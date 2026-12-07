import json
import tempfile
import unittest
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import numpy as np

from nbio.artifact import load_release, train_release
from nbio.domain import CATALOG, PLAN_BY_ID, Campaign, History, Product, Profile, exclusion_reasons
from nbio.evaluation import Totals, benchmark, select_model
from nbio.ranking import FACTORS, FittedModels, fit, recommend
from nbio.synthetic import END, VALIDATION_START, generate


class EligibilityTests(unittest.TestCase):
    def setUp(self):
        self.profile = Profile((Product.HOME, Product.AUTO, Product.PET), 2000, 2)
        self.plan = PLAN_BY_ID["home-2"]

    def test_budget_and_existing_contract_are_hard_exclusions(self):
        history = History(owned={Product.HOME})
        self.assertIn("product_already_held", exclusion_reasons(self.plan, self.profile, history, END))
        self.assertIn("above_monthly_budget",
                      exclusion_reasons(PLAN_BY_ID["auto-1"], self.profile, history, END))
        self.assertIn("need_not_declared",
                      exclusion_reasons(PLAN_BY_ID["travel-1"], self.profile, history, END))

    def test_repeat_and_decline_use_half_open_intervals(self):
        history = History(
            last_shown={self.plan.id: END - timedelta(days=20)},
            last_declined={self.plan.id: END - timedelta(days=59)},
        )
        self.assertEqual(exclusion_reasons(self.plan, self.profile, history, END),
                         ("declined_recently", "shown_recently"))
        self.assertEqual(exclusion_reasons(self.plan, self.profile, history, END + timedelta(days=1)), ())

    def test_one_formula_per_product_with_cold_start_fallback(self):
        fitted = FittedModels(np.linspace(0, 1, num=len(CATALOG)), np.zeros((len(CATALOG), FACTORS)), {})
        result = recommend(fitted, self.profile, History(owned={Product.PET}), as_of=END, model="als", k=6)
        self.assertEqual(result.effective_model, "popularity_fallback")
        self.assertEqual([offer.plan.product for offer in result.offers], [Product.HOME])
        self.assertTrue(all("als" not in offer.components for offer in result.offers))
        empty = recommend(fitted, self.profile, History(owned={Product.HOME, Product.PET}),
                          as_of=END, model="hybrid", k=6)
        self.assertEqual(empty.offers, ())

    def test_history_is_strictly_prior_to_view_date(self):
        dataset = generate(seed=19, customer_count=60)
        first = dataset.campaigns[0]
        before = dataset.history_at(first.when)[first.customer_id]
        after = dataset.history_at(first.when + timedelta(days=1))[first.customer_id]
        self.assertNotIn(first.shown[0], before.last_shown)
        self.assertIn(first.shown[0], after.last_shown)


class BenchmarkTests(unittest.TestCase):
    def test_rank_metrics_use_requested_k(self):
        fitted = FittedModels(np.ones(len(CATALOG)), np.zeros((len(CATALOG), FACTORS)), {})
        ranking = recommend(fitted, Profile((Product.HOME,), 1200, 1), History(),
                            as_of=END, model="content", k=3)
        metrics = Totals()
        metrics.add(ranking, "home-1", invalid=0)
        single = metrics.report(3)
        self.assertEqual(single["precision_at_k"], 0.333333)
        for key in ("recall_at_k", "map_at_k", "ndcg_at_k", "product_hit_at_k"):
            self.assertEqual(single[key], 1.0)
        metrics.add(ranking, "home-2", invalid=0)
        self.assertEqual(metrics.report(3)["recall_at_k"], 0.5)
        self.assertEqual(metrics.report(3)["product_hit_at_k"], 1.0)

    def test_training_cannot_see_campaign_at_or_after_cutoff(self):
        dataset = generate(seed=19, customer_count=80)
        fitted = fit(dataset)
        customer = dataset.customers[0]
        injected = Campaign(VALIDATION_START, customer.id, ("travel-3",), "travel-3", "travel-3")
        mutated = replace(dataset, campaigns=tuple(sorted((*dataset.campaigns, injected),
                                                          key=lambda row: (row.when, row.customer_id))))
        result = fit(mutated)
        np.testing.assert_array_equal(fitted.popularity, result.popularity)
        np.testing.assert_array_equal(fitted.items, result.items)
        self.assertEqual(set(fitted.users), set(result.users))

    def test_default_is_selected_on_validation_with_independent_holdout(self):
        _, report = benchmark(generate(seed=2607, customer_count=180))
        self.assertEqual(report["default_model"], select_model(report["validation"]))
        self.assertEqual(report["windows"]["train"][1], report["windows"]["validation"][0])
        self.assertEqual(report["windows"]["validation"][1], report["windows"]["test"][0])
        for cohorts in report["test"].values():
            self.assertEqual(cohorts["all"]["cases"], cohorts["cold"]["cases"] + cohorts["warm"]["cases"])
            self.assertEqual(cohorts["all"]["eligibility_violations"], 0)
            self.assertGreater(cohorts["all"]["cases"], 0)

    def test_versioned_artifact_reloads_and_detects_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            release_file = Path(directory) / "release.json"
            expected = train_release(release_file, customers=180)
            self.assertEqual(load_release(release_file).report, expected)
            tampered = json.loads(release_file.read_text())
            tampered["payload"]["report"]["synthetic_customers"] += 1
            release_file.write_text(json.dumps(tampered))
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                load_release(release_file)
