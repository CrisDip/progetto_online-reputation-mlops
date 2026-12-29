from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

LABELS = ["negative", "neutral", "positive"]


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "model" in data
    assert "revision" in data


def test_predict_valid_input():
    response = client.post("/predict", json={"text": "I love this product!"})
    assert response.status_code == 200
    data = response.json()
    assert "label" in data
    assert "score" in data
    assert "probabilities" in data
    assert data["label"] in LABELS
    assert isinstance(data["score"], float)
    assert 0 <= data["score"] <= 1


def test_predict_returns_three_probabilities():
    response = client.post("/predict", json={"text": "I love this product!"})
    probabilities = response.json()["probabilities"]
    assert len(probabilities) == 3
    assert sorted(probabilities.keys()) == LABELS
    assert abs(sum(probabilities.values()) - 1) < 1e-3  # Le tre probabilità devono sommare 1


def test_empty_text():
    response = client.post("/predict", json={"text": ""})
    assert response.status_code == 400


def test_text_too_long():
    long_text = "a" * 1001
    response = client.post("/predict", json={"text": long_text})
    assert response.status_code == 400
    assert "1000" in response.json()["detail"]


def test_wrong_type():
    response = client.post("/predict", json={"text": 123})
    assert response.status_code == 422  # Testiamo che lo schema di validazione di FastAPI funzioni correttamente


def test_metrics_endpoint():
    client.post("/predict", json={"text": "I love this product!"})  # Effettuiamo una richiesta per generare metriche
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "sentiment_requests_total" in response.text
    assert "sentiment_predictions_total" in response.text
    assert "sentiment_text_length" in response.text
