import argparse
import json
from pathlib import Path

from .artifact import DEFAULT_ARTIFACT, train_release
from .synthetic import DEFAULT_CUSTOMERS, DEFAULT_SEED


def main() -> None:
    parser = argparse.ArgumentParser(description="Next Best Insurance Offer synthetic research demo.")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Fit rankers and evaluate the temporal holdout.")
    train.add_argument("--seed", type=int, default=DEFAULT_SEED)
    train.add_argument("--customers", type=int, default=DEFAULT_CUSTOMERS)
    train.add_argument("--output", type=Path, default=DEFAULT_ARTIFACT)
    train.add_argument("--report", type=Path)

    serve = commands.add_parser("serve", help="Serve the API and recommendation workbench.")
    serve.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()
    if args.command == "train":
        report = train_release(args.output, seed=args.seed, customers=args.customers, report_path=args.report)
        model = report["default_model"]
        print(json.dumps({
            "artifact": str(args.output),
            "synthetic_customers": report["synthetic_customers"],
            "impressions": report["impressions"],
            "selected": model,
            "test_ndcg_at_3": report["test"][model]["all"]["ndcg_at_k"],
        }))
    else:
        import uvicorn

        from .api import create_app

        uvicorn.run(create_app(args.artifact), host=args.host, port=args.port, limit_concurrency=64)


if __name__ == "__main__":
    main()
