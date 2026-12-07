# Next Best Insurance Offer

[![Check recommendations](https://github.com/Simo-Mesbahi/next-best-insurance-offer/actions/workflows/ci.yml/badge.svg)](https://github.com/Simo-Mesbahi/next-best-insurance-offer/actions/workflows/ci.yml)

An explainable recommender that ranks **insurance products and specific coverage plans** for fictional customer profiles. It applies the same eligibility rules before offline evaluation and API ranking. The workbench lets you compare four models, inspect plans and explore the measured benchmark.

**En bref** — un moteur de recommandation produit + formule, avec budget déclaré, contrats détenus, délai après refus et comparaison chronologique des modèles. Les profils, offres et montants sont synthétiques.

## Run locally

Requires Python 3.12.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install ".[test]"
python -m nbio train
python -m nbio serve
```

Open the [workbench](http://127.0.0.1:8000/) or the [interactive API reference](http://127.0.0.1:8000/docs). The server checks the artifact digest, catalog and dataset fingerprint at startup. Requests use the loaded model.

```sh
docker build -t next-best-insurance-offer .
docker run --rm -p 127.0.0.1:8000:8000 next-best-insurance-offer
```

## How an offer is ranked

```mermaid
flowchart LR
    Profile["Declared profile"] --> Eligibility["Eligibility rules"]
    Prior["Past campaigns"] --> Eligibility
    Catalogue["Plan catalogue"] --> Eligibility
    Eligibility --> Ranking["Rank eligible plans"]
    Ranking --> Offers["One plan per product"]
```

The catalog covers 18 plans across home, auto, travel, pet, bike and devices. A plan must match a declared need and fit within the monthly budget. An existing contract excludes the corresponding product. The repeat window is 21 days for a shown plan and 60 days for a declined plan. The top list contains at most one plan per product.

- **Popularity** ranks by smoothed historical acceptances per impression.
- **Content-based** ranks by declared need priority, preferred coverage tier and budget fit.
- **Implicit ALS** learns customer and plan factors from quotes and acceptances. Profiles without collaborative history use popularity.
- **Hybrid** combines content-based, ALS and popularity scores. Profiles without collaborative history use content and popularity.

The API returns ranking scores, component scores, and the eligibility facts for a selected plan. Scores express relative rank on the synthetic catalog. Plans are hypothetical alternatives with fictional EUR prices.

## Measured benchmark

The default dataset has **1,000 customers**, **6,168 campaigns** and **26,404 impressions**. Validation selects the default by NDCG@3. The held-out test contains **428 observed acceptances**, including **245** from profiles without fitted collaborative history. All four rankers used identical candidate rules and produced zero eligibility violations.

| Model | Validation NDCG@3 | Test Precision@3 | Test Recall@3 | Test MAP@3 | Test NDCG@3 |
|---|---:|---:|---:|---:|---:|
| Popularity | 0.414 | 0.177 | 0.530 | 0.407 | 0.438 |
| **Content-based** | **0.593** | **0.222** | **0.666** | **0.588** | **0.608** |
| Implicit ALS | 0.410 | 0.167 | 0.502 | 0.384 | 0.414 |
| Hybrid | 0.578 | 0.218 | 0.654 | 0.580 | 0.599 |

| Window | Start inclusive | End exclusive |
|---|---|---|
| Fit | 2025-01-01 | 2025-09-01 |
| Validate | 2025-09-01 | 2025-11-01 |
| Test | 2025-11-01 | 2026-01-01 |

Each evaluation ranks the eligible catalog using only campaigns before that decision. Each labeled campaign has one accepted plan. Precision uses the requested K as its denominator even when fewer plans qualify. Recall measures retrieval of the exact accepted plan. MAP is the mean reciprocal rank for these single-label cases. The report also includes product hit rate, catalog coverage, and cold-start and warm cohorts.

Observed labels come from simulated exposures, and the simulator links declared preferences to acceptances. Results describe this offline synthetic benchmark. The aggregate report and dataset fingerprint are reproducible. [Benchmark JSON](reports/benchmark.json)

## API

| Method | Route | Response |
|---|---|---|
| GET | `/health` | Readiness, release ID and chosen default |
| GET | `/catalog` · `/demo/customers` | Fictional products, formulas and profiles |
| POST | `/recommend` | Up to six ranked offers with reasons |
| POST | `/recommend-batch` | Up to 20 results in request order |
| POST | `/explain` | Recommendation status or exclusion codes for one plan |
| GET | `/evaluation` · `/metrics` | Aggregate benchmark and process-local HTTP counters |

```sh
curl -sS http://127.0.0.1:8000/recommend \\
  -H 'Content-Type: application/json' \\
  -d '{
    "profile": {
      "needs": ["home", "travel", "auto"],
      "monthly_budget_cents": 4000,
      "preferred_tier": 2,
      "held_products": ["home"]
    },
    "k": 3
  }'
```

Use a `customer_id` instead of `profile` for the saved synthetic scenarios. The request contract accepts either input source and limits the JSON payload to 64 KiB. Batch requests report an unknown ID in its original position. Ranking requires zero network calls. HTTP counters aggregate routes and response statuses.

## Verify the release

```sh
python -m unittest discover -s tests -v
python -m nbio train --report /tmp/nbio-benchmark.json
diff -u reports/benchmark.json /tmp/nbio-benchmark.json
```

GitHub Actions also exercises the desktop and mobile workbench in Chrome and checks the Docker image. The browser check publishes a screenshot as a workflow artifact.

- `src/nbio/domain.py` defines the catalog and eligibility.
- `src/nbio/synthetic.py` creates the dated benchmark dataset.
- `src/nbio/ranking.py` and `src/nbio/evaluation.py` fit rankers and evaluate the temporal holdout.
- `src/nbio/api.py` and `src/nbio/static/` expose the service and workbench.

[MIT license](LICENSE)
