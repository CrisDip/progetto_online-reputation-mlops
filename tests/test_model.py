import pandas as pd
from fastapi.testclient import TestClient
from app.main import app, preprocess

client = TestClient(app)

MIN_ACCURACY = 0.65  # Fissiamo una soglia minima di accuracy per testare la qualità del modello
N_EXAMPLES = 50  # Numero di esempi sui quali si svolge il test di accuracy


def test_clearly_positive():
    response = client.post("/predict", json={"text": "I love this product, it is absolutely amazing!"})
    assert response.status_code == 200
    data = response.json()
    assert data["label"] == "positive"


def test_clearly_negative():
    response = client.post("/predict", json={"text": "This is terrible, the worst experience I've ever had!"})
    assert response.status_code == 200
    data = response.json()
    assert data["label"] == "negative"


def test_same_input_same_output():
    text = "I love this product, it is absolutely amazing!"
    response1 = client.post("/predict", json={"text": text})
    response2 = client.post("/predict", json={"text": text})
    assert response1.status_code == 200
    assert response2.status_code == 200
    data1 = response1.json()
    data2 = response2.json()
    assert data1["label"] == data2["label"]
    assert abs(data1["score"] - data2["score"]) < 1e-6


# Test sulla funzione preprocess su link e mezioni
def test_preprocess_mentions():
    assert preprocess("Hello @john_mac") == "Hello @user"


def test_preprocess_link():
    assert preprocess("Check this out: https://example.com/example") == "Check this out: http"


def test_preprocess_combined():
    text = "Hello @john_mac, check this out: https://example.com/example"
    expected = "Hello @user, check this out: http"
    assert preprocess(text) == expected


def test_preprocess_no_change():
    text = "This is a normal sentence, nothing to do."
    expected = "This is a normal sentence, nothing to do."
    assert preprocess(text) == expected


def test_predict_with_preprocess():
    text = "This @brand is the worst service ever: http://brand.com"
    response = client.post("/predict", json={"text": text})
    assert response.status_code == 200
    data = response.json()
    assert data["label"] == "negative"


# Test sull'accuracy del modello su un campione di esempi del dataset pubblico
def test_model_accuracy_on_fixed_examples():
    df = pd.read_csv("data/text_samples.csv")
    df = df.head(N_EXAMPLES)  # Rendiamo il test ripetibile prendendo sempre gli stessi esempi

    correct = 0

    for index, row in df.iterrows():
        response = client.post("/predict", json={"text": row["text"]})
        assert response.status_code == 200
        data = response.json()
        if data["label"] == row["label_name"]:
            correct += 1

    accuracy = correct / len(df)
    print(f"Accuracy sul campione fisso: {accuracy:.3f}")
    assert accuracy >= MIN_ACCURACY, f"Accuracy troppo bassa: {accuracy:.3f}, soglia minima: {MIN_ACCURACY}"
