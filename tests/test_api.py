import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

from fastapi.testclient import TestClient

from nbio.api import MAX_REQUEST_BYTES, create_app
from nbio.artifact import train_release

PROFILE = {
    "needs": ["home", "travel", "auto"],
    "monthly_budget_cents": 4000,
    "preferred_tier": 2,
    "held_products": ["home"],
}


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        contexts = ExitStack()
        cls.addClassCleanup(contexts.close)
        directory = Path(contexts.enter_context(tempfile.TemporaryDirectory()))
        artifact = directory / "release.json"
        cls.report = train_release(artifact, customers=180)
        cls.api = contexts.enter_context(TestClient(create_app(artifact)))

    def test_health_static_workbench_and_openapi(self):
        health = self.api.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["default_model"], self.report["default_model"])
        self.assertEqual(health.json()["dataset"], "synthetic")
        home = self.api.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertIn("Insurance offer ranking", home.text)
        self.assertIn("default-src 'self'", home.headers["Content-Security-Policy"])
        self.assertEqual(self.api.get("/static/workbench.js").status_code, 200)
        self.assertIn("/recommend-batch", self.api.get("/openapi.json").json()["paths"])

    def test_custom_ranking_returns_product_and_formula(self):
        response = self.api.post("/recommend", json={"profile": PROFILE, "k": 3})
        self.assertEqual(response.status_code, 200)
        offers = response.json()["offers"]
        self.assertEqual({offer["product"] for offer in offers}, {"travel", "auto"})
        self.assertTrue(all(offer["monthly_cents"] <= 4000 for offer in offers))
        self.assertTrue(all(offer["currency"] == "EUR" and offer["tier"] for offer in offers))
        self.assertEqual([offer["rank"] for offer in offers], [1, 2])

    def test_explanation_distinguishes_ranked_alternative_and_excluded_plans(self):
        query = {"profile": PROFILE, "model": "content", "k": 3}
        ranking = self.api.post("/recommend", json=query).json()
        included = ranking["offers"][0]["id"]
        payload = self.api.post("/explain", json={**query, "plan_id": included}).json()
        self.assertEqual(payload["status"], "recommended")
        self.assertEqual(payload["offer"]["score"], ranking["offers"][0]["score"])
        rejected = self.api.post("/explain", json={**query, "plan_id": "home-1"}).json()
        self.assertIn("product_already_held", rejected["reason_codes"])
        ranked_ids = {offer["id"] for offer in ranking["offers"]}
        alternative = next(plan for plan in ("travel-1", "travel-2", "travel-3") if plan not in ranked_ids)
        result = self.api.post("/explain", json={**query, "plan_id": alternative}).json()
        self.assertEqual(result["status"], "eligible_alternative")
        self.assertIsNone(result["offer"]["rank"])

    def test_batch_is_bounded_and_preserves_partial_outcomes(self):
        first = self.api.get("/demo/customers").json()[0]["id"]
        response = self.api.post("/recommend-batch", json={
            "requests": [{"customer_id": first}, {"customer_id": "SYN-9999"}, {"profile": PROFILE}],
        })
        self.assertEqual(response.status_code, 200)
        self.assertEqual([row["status"] for row in response.json()], ["ok", "unknown_customer", "ok"])
        self.assertEqual(self.api.post("/recommend", json={"customer_id": "SYN-9999"}).status_code, 404)
        oversized = {"requests": [{"profile": PROFILE}] * 21}
        self.assertEqual(self.api.post("/recommend-batch", json=oversized).status_code, 422)

    def test_validation_rejects_unexpected_or_ambiguous_inputs(self):
        for body in (
            {"profile": PROFILE, "customer_id": "SYN-0001"},
            {"profile": {**PROFILE, "needs": ["home", "home"]}},
            {"profile": {**PROFILE, "email": "unused@example.invalid"}},
            {"profile": PROFILE, "k": 7},
            {"profile": {**PROFILE, "monthly_budget_cents": "4000"}},
        ):
            with self.subTest(body=body):
                self.assertEqual(self.api.post("/recommend", json=body).status_code, 422)

    def test_body_limit_applies_to_declared_and_streamed_content(self):
        body = b" " * (MAX_REQUEST_BYTES + 1)
        self.assertEqual(self.api.post("/recommend", content=body).status_code, 413)
        self.assertEqual(self.api.post("/recommend", content=iter([body[:16384], body[16384:]])).status_code, 413)
        response = self.api.post("/recommend", json={"profile": PROFILE})
        self.assertEqual(response.headers["cache-control"], "no-store")

    def test_concurrent_reads_remain_deterministic(self):
        def score(_):
            response = self.api.post("/recommend", json={"profile": PROFILE})
            self.assertEqual(response.status_code, 200)
            return response.json()

        with ThreadPoolExecutor(max_workers=8) as pool:
            outcomes = list(pool.map(score, range(32)))
        self.assertTrue(all(item == outcomes[0] for item in outcomes))
        metrics = self.api.get("/metrics").text
        self.assertIn('nbio_http_requests_total{route="/recommend",status="200"}', metrics)
        self.assertNotIn("SYN-", metrics)
