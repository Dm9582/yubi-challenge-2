"""Integration tests for the FastAPI service and the argparse CLI."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from typing import Any

import pandas as pd
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.cli import main
from src.config import json_safe
from tests.helpers import make_request


def _payload(**overrides: Any) -> dict[str, Any]:
    return make_request(**overrides).model_dump(mode="json")


def test_health_model_and_single_prediction(system) -> None:
    with TestClient(create_app(system.config)) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert health.json()["model_loaded"] is True

        info = client.get("/model")
        assert info.status_code == 200
        body = info.json()
        assert body["model_version"]
        assert body["n_features"] == len(system.bundle.feature_names)
        assert body["regime_threshold_bps"] == system.bundle.regime_threshold_bps

        response = client.post("/predict", json=_payload(instrument_id="API-1"))
        assert response.status_code == 200
        result = response.json()
        assert result["instrument_id"] == "API-1"
        assert set(result["intervals"]) == {"50", "80", "90", "95"}
        assert result["point"]["spread_bps"] > 0.0
        assert result["point"]["dirty_price"] > 0.0


def test_batch_prediction_and_schema_errors(system) -> None:
    with TestClient(create_app(system.config)) as client:
        batch = client.post(
            "/predict/batch",
            json={
                "requests": [
                    _payload(instrument_id="API-B1", rating="AAA"),
                    _payload(instrument_id="API-B2", rating="BB"),
                ]
            },
        )
        assert batch.status_code == 200
        assert [item["instrument_id"] for item in batch.json()] == ["API-B1", "API-B2"]

        duplicate = client.post(
            "/predict/batch",
            json={
                "requests": [
                    _payload(instrument_id="API-DUP"),
                    _payload(instrument_id="API-DUP", rating="BBB"),
                ]
            },
        )
        assert duplicate.status_code == 422

        bad_rating = _payload()
        bad_rating["rating"] = "CCC"
        bad_rating_response = client.post("/predict", json=bad_rating)
        assert bad_rating_response.status_code == 422

        empty = client.post("/predict/batch", json={"requests": []})
        assert empty.status_code == 422


def test_concurrent_predictions_are_serialized_and_deterministic(system) -> None:
    payload = _payload(instrument_id="API-CONC")
    with TestClient(create_app(system.config)) as client:
        baseline = client.post("/predict", json=payload)
        assert baseline.status_code == 200
        expected = baseline.json()

        def call(_: int) -> tuple[int, dict[str, Any]]:
            response = client.post("/predict", json=payload)
            return response.status_code, response.json()

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(call, range(8)))

    assert all(status == 200 for status, _ in results)
    assert all(body == expected for _, body in results)


def test_missing_artifact_is_a_clean_degraded_service(system, tmp_path) -> None:
    config = replace(system.config, reports_dir=tmp_path / "no-artifacts")
    with TestClient(create_app(config)) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "degraded"
        assert health.json()["model_loaded"] is False
        prediction = client.post("/predict", json=_payload())
        assert prediction.status_code == 503
        assert "model" in prediction.json()["detail"].lower()


def test_api_console_is_self_contained(system) -> None:
    with TestClient(create_app(system.config)) as client:
        index = client.get("/")
        assert index.status_code == 200
        assert index.json()["service"] == "illiquid-asset-valuation"
        assert "/predict" in index.json()["endpoints"]

        docs = client.get("/docs")
        assert docs.status_code == 200
        assert docs.headers["content-type"].startswith("text/html")
        assert "Illiquid Asset Valuation API" in docs.text
        assert "Run prediction" in docs.text
        assert "cdn.jsdelivr.net" not in docs.text
        assert "swagger-ui" not in docs.text


def _write_config(system, path):
    config = system.config
    payload = {
        "seed": config.seed,
        "as_of": config.as_of,
        "lookback_days": config.lookback_days,
        "data_dir": str(config.data_dir),
        "stress_dir": str(config.stress_dir),
        "reports_dir": str(config.reports_dir),
        "model": asdict(config.model),
        "calibration": asdict(config.calibration),
        "abstention": asdict(config.abstention),
    }
    path.write_text(json.dumps(json_safe(payload), indent=2), encoding="utf-8")


def test_cli_predict_writes_csv_and_json(system, tmp_path) -> None:
    config_path = tmp_path / "config.json"
    _write_config(system, config_path)
    requests = pd.DataFrame(
        [
            make_request(instrument_id="CLI-1").model_dump(mode="json"),
            make_request(instrument_id="CLI-2", rating="BBB").model_dump(mode="json"),
        ]
    )
    request_path = tmp_path / "requests.csv"
    requests.to_csv(request_path, index=False)

    csv_path = tmp_path / "predictions.csv"
    assert (
        main(
            [
                "--config",
                str(config_path),
                "predict",
                "--input",
                str(request_path),
                "--output",
                str(csv_path),
            ]
        )
        == 0
    )
    output = pd.read_csv(csv_path)
    assert list(output["instrument_id"]) == ["CLI-1", "CLI-2"]
    assert output["spread_bps"].notna().all()
    assert output["dirty_price"].gt(0).all()
    assert "spread_bps_90_low" in output.columns

    json_path = tmp_path / "predictions.json"
    assert (
        main(
            [
                "--config",
                str(config_path),
                "predict",
                "--input",
                str(request_path),
                "--output",
                str(json_path),
                "--format",
                "json",
            ]
        )
        == 0
    )
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(payload) == 2
    assert payload[0]["instrument_id"] == "CLI-1"
