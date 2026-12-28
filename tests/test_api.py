import hashlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import app
from database import db


BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "xgboost_model.ubj"

EXPECTED_MODEL_SHA256 = (
    "2050dda95bbf6488f9b0e15b694918df1"
    "a04a9869db45f2f433b9bf132cd50bd"
)


@pytest.fixture
def client(tmp_path, monkeypatch):

    monkeypatch.setattr(
        db,
        "DB_PATH",
        tmp_path / "test_fraudshield.db"
    )

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def legitimate_transaction():

    return {
        "transaction_id": "API_TEST_001",
        "step": 25,
        "type": "PAYMENT",
        "amount": 1500.0,
        "oldbalanceOrg": 50000.0,
        "oldbalanceDest": 20000.0
    }


@pytest.fixture
def fraud_pattern_transaction():

    return {
        "transaction_id": "API_TEST_002",
        "step": 48,
        "type": "TRANSFER",
        "amount": 250000.0,
        "oldbalanceOrg": 250000.0,
        "oldbalanceDest": 10000.0
    }


def test_health_endpoint(client):

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_swagger_documentation(client):

    response = client.get("/docs")

    assert response.status_code == 200


def test_openapi_schema(client):

    response = client.get("/openapi.json")

    assert response.status_code == 200
    assert "/api/predict" in response.json()["paths"]


def test_model_information(client):

    response = client.get("/api/model-info")

    assert response.status_code == 200

    result = response.json()

    assert result["model_name"] == "XGBoost"
    assert result["feature_count"] == 16
    assert result["model_frozen"] is True
    assert result["production_ready"] is False

    assert result["classification_threshold"] == pytest.approx(
        0.548647403717041
    )


def test_legitimate_prediction(
    client,
    legitimate_transaction
):

    response = client.post(
        "/api/predict",
        json=legitimate_transaction
    )

    assert response.status_code == 200

    result = response.json()

    assert result["saved_to_database"] is True

    assessment = result["assessment"]

    assert assessment["prediction"]["predicted_label"] == 0
    assert assessment["decision"] == "ALLOW"
    assert assessment["risk_score"] == 0


def test_fraud_pattern_prediction(
    client,
    fraud_pattern_transaction
):

    response = client.post(
        "/api/predict",
        json=fraud_pattern_transaction
    )

    assert response.status_code == 200

    assessment = response.json()["assessment"]

    assert assessment["prediction"]["predicted_label"] == 1
    assert assessment["decision"] == "BLOCK"
    assert assessment["risk_score"] == 100


def test_duplicate_transaction(
    client,
    legitimate_transaction
):

    first = client.post(
        "/api/predict",
        json=legitimate_transaction
    )

    second = client.post(
        "/api/predict",
        json=legitimate_transaction
    )

    assert first.status_code == 200
    assert second.status_code == 409

    statistics = client.get(
        "/api/statistics"
    ).json()["statistics"]

    assert statistics["total_transactions"] == 1


@pytest.mark.parametrize(
    "field,value",
    [
        ("amount", -100),
        ("oldbalanceOrg", -500),
        ("oldbalanceDest", -500),
        ("step", 0),
        ("step", True),
        ("type", "UNKNOWN"),
        ("transaction_id", ""),
        ("transaction_id", "   "),
        ("amount", "invalid")
    ]
)
def test_invalid_transactions(
    client,
    legitimate_transaction,
    field,
    value
):

    legitimate_transaction[field] = value

    response = client.post(
        "/api/predict",
        json=legitimate_transaction
    )

    assert response.status_code == 422


def test_missing_field(
    client,
    legitimate_transaction
):

    legitimate_transaction.pop("amount")

    response = client.post(
        "/api/predict",
        json=legitimate_transaction
    )

    assert response.status_code == 422


def test_unexpected_field(
    client,
    legitimate_transaction
):

    legitimate_transaction["isFraud"] = 1

    response = client.post(
        "/api/predict",
        json=legitimate_transaction
    )

    assert response.status_code == 422


def test_empty_transaction_history(client):

    response = client.get("/api/transactions")

    assert response.status_code == 200
    assert response.json()["count"] == 0


def test_transaction_history(
    client,
    legitimate_transaction
):

    response = client.post(
        "/api/predict",
        json=legitimate_transaction
    )

    assert response.status_code == 200

    history = client.get("/api/transactions")

    assert history.status_code == 200
    assert history.json()["count"] == 1

    transaction = history.json()["transactions"][0]

    assert transaction["transaction_id"] == "API_TEST_001"


def test_transaction_details(
    client,
    legitimate_transaction
):

    response = client.post(
        "/api/predict",
        json=legitimate_transaction
    )

    assert response.status_code == 200

    details = client.get(
        "/api/transactions/API_TEST_001"
    )

    assert details.status_code == 200

    transaction = details.json()["transaction"]

    assert transaction["decision"] == "ALLOW"
    assert transaction["assessment"]["risk_score"] == 0


def test_transaction_not_found(client):

    response = client.get(
        "/api/transactions/DOES_NOT_EXIST"
    )

    assert response.status_code == 404


def test_empty_statistics(client):

    response = client.get("/api/statistics")

    assert response.status_code == 200

    statistics = response.json()["statistics"]

    assert statistics["total_transactions"] == 0
    assert statistics["average_risk_score"] == 0


def test_dashboard_statistics(
    client,
    legitimate_transaction,
    fraud_pattern_transaction
):

    first = client.post(
        "/api/predict",
        json=legitimate_transaction
    )

    second = client.post(
        "/api/predict",
        json=fraud_pattern_transaction
    )

    assert first.status_code == 200
    assert second.status_code == 200

    response = client.get("/api/statistics")

    assert response.status_code == 200

    statistics = response.json()["statistics"]

    assert statistics["total_transactions"] == 2
    assert statistics["allowed_transactions"] == 1
    assert statistics["blocked_transactions"] == 1
    assert statistics["review_transactions"] == 0
    assert statistics["model_flagged_transactions"] == 1
    assert statistics["average_risk_score"] == 50


def test_explanation_endpoint(
    client,
    legitimate_transaction
):

    response = client.post(
        "/api/explain",
        json=legitimate_transaction
    )

    assert response.status_code == 200

    explanation = response.json()["explanation"]

    assert explanation["transaction_id"] == "API_TEST_001"

    assert explanation["shap_summary"]["total_features"] == 16

    assert explanation["generative_ai_used"] is False
    assert explanation["causal_explanation"] is False
    assert explanation["production_ready"] is False

    assert explanation["human_readable_explanation"]


def test_explanation_does_not_insert_transaction(
    client,
    legitimate_transaction
):

    response = client.post(
        "/api/explain",
        json=legitimate_transaction
    )

    assert response.status_code == 200

    history = client.get("/api/transactions")

    assert history.json()["count"] == 0


@pytest.mark.parametrize("top_n", [0, 17, -1])
def test_invalid_top_n(
    client,
    legitimate_transaction,
    top_n
):

    response = client.post(
        f"/api/explain?top_n={top_n}",
        json=legitimate_transaction
    )

    assert response.status_code == 422


@pytest.mark.parametrize("limit", [0, -1, 1001])
def test_invalid_history_limit(client, limit):

    response = client.get(
        f"/api/transactions?limit={limit}"
    )

    assert response.status_code == 422


def test_history_limit(
    client,
    legitimate_transaction,
    fraud_pattern_transaction
):

    first = client.post(
        "/api/predict",
        json=legitimate_transaction
    )

    second = client.post(
        "/api/predict",
        json=fraud_pattern_transaction
    )

    assert first.status_code == 200
    assert second.status_code == 200

    response = client.get(
        "/api/transactions?limit=1"
    )

    assert response.status_code == 200
    assert response.json()["count"] == 1


def test_model_integrity(
    client,
    legitimate_transaction
):

    before_hash = hashlib.sha256(
        MODEL_PATH.read_bytes()
    ).hexdigest()

    response = client.post(
        "/api/predict",
        json=legitimate_transaction
    )

    assert response.status_code == 200

    after_hash = hashlib.sha256(
        MODEL_PATH.read_bytes()
    ).hexdigest()

    assert before_hash == EXPECTED_MODEL_SHA256
    assert after_hash == EXPECTED_MODEL_SHA256
    assert before_hash == after_hash