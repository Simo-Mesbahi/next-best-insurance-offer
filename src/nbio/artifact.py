import hashlib
import hmac
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import __version__
from .domain import CATALOG
from .evaluation import PROTOCOL, benchmark
from .ranking import FACTORS, MODELS, FittedModels
from .synthetic import DEFAULT_CUSTOMERS, DEFAULT_SEED, END, GENERATOR_VERSION, Dataset, canonical_bytes, generate

ARTIFACT_SCHEMA = 1
DEFAULT_ARTIFACT = Path("artifacts/release.json")
MAX_ARTIFACT_BYTES = 16_000_000


@dataclass(frozen=True, slots=True)
class Release:
    id: str
    dataset: Dataset
    fitted: FittedModels
    report: dict


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as out:
        temporary = Path(out.name)
        out.write(data)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def train_release(
    destination: Path, *, seed: int = DEFAULT_SEED, customers: int = DEFAULT_CUSTOMERS,
    report_path: Path | None = None,
) -> dict:
    if report_path is not None and destination.resolve() == report_path.resolve():
        raise ValueError("The release artifact and aggregate report need different paths.")
    dataset = generate(seed, customers)
    fitted, report = benchmark(dataset)
    payload = {
        "schema_version": ARTIFACT_SCHEMA,
        "package_version": __version__,
        "generator_version": GENERATOR_VERSION,
        "as_of": END.isoformat(),
        "plan_ids": [plan.id for plan in CATALOG],
        "popularity": fitted.popularity.tolist(),
        "item_factors": fitted.items.tolist(),
        "user_factors": {customer_id: vector.tolist() for customer_id, vector in fitted.users.items()},
        "report": report,
    }
    checksum = hashlib.sha256(canonical_bytes(payload)).hexdigest()
    _write_json(destination, {"sha256": checksum, "payload": payload})
    if report_path is not None:
        _write_json(report_path, report)
    return report


def _array(raw: object, shape: tuple[int, ...]) -> np.ndarray:
    values = np.asarray(raw, dtype=float)
    if values.shape != shape or not np.isfinite(values).all():
        raise ValueError("Invalid model dimensions or values.")
    values.setflags(write=False)
    return values


def load_release(path: Path) -> Release:
    if not path.is_file():
        raise FileNotFoundError(f"Release artifact missing at {path}. Run python -m nbio train first.")
    if path.stat().st_size > MAX_ARTIFACT_BYTES:
        raise ValueError("Release artifact exceeds the supported size.")
    envelope = json.loads(path.read_text(encoding="utf-8"))
    try:
        payload = envelope["payload"]
        checksum = hashlib.sha256(canonical_bytes(payload)).hexdigest()
        if not hmac.compare_digest(checksum, envelope["sha256"]):
            raise ValueError("Release artifact checksum mismatch.")
        if (
            payload["schema_version"] != ARTIFACT_SCHEMA
            or payload["package_version"] != __version__
            or payload["generator_version"] != GENERATOR_VERSION
            or payload["as_of"] != END.isoformat()
            or payload["plan_ids"] != [plan.id for plan in CATALOG]
        ):
            raise ValueError("Release artifact does not match this runtime.")
        report = payload["report"]
        if report["protocol"] != PROTOCOL or report["default_model"] not in MODELS:
            raise ValueError("Unsupported evaluation protocol or default model.")
        dataset = generate(report["seed"], report["synthetic_customers"])
        if dataset.fingerprint() != report["dataset_sha256"]:
            raise ValueError("Synthetic dataset fingerprint mismatch.")
        user_ids = {customer.id for customer in dataset.customers}
        user_factors = payload["user_factors"]
        if user_factors.keys() - user_ids:
            raise ValueError("Unknown collaborative profile in artifact.")
        models = FittedModels(
            _array(payload["popularity"], (len(CATALOG),)),
            _array(payload["item_factors"], (len(CATALOG), FACTORS)),
            {customer_id: _array(vector, (FACTORS,)) for customer_id, vector in user_factors.items()},
        )
    except (AttributeError, KeyError, TypeError) as error:
        raise ValueError("Invalid release artifact structure.") from error
    return Release(checksum[:16], dataset, models, report)
