import re
import time
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel
from transformers import pipeline
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"
# Versione esatta del modello su HuggingFace che stiamo usando qui
MODEL_REVISION = "3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7"
MAX_TEXT_CHARS = 1000  # Lunghezza massima del testo accettato in caratteri

app = FastAPI()

# Definizione metriche per Prometheus
REQUESTS = Counter(
    "sentiment_requests_total",
    "Numero totale di richieste ricevute",
    ["status"],
)
LATENCY = Histogram(
    "sentiment_request_duration_seconds",
    "Tempo di risposta in secondi",
)
PREDICTIONS = Counter(
    "sentiment_predictions_total",
    "Numero di predizioni per classe",
    ["label"],
)
TEXT_LENGTH = Histogram(
    "sentiment_text_length_chars",
    "Lunghezza in caratteri dei testi ricevuti",
    buckets=[10, 25, 50, 100, 150, 200, 280, 500, 1000],
)
CONFIDENCE = Histogram(
    "sentiment_prediction_confidence",
    "Probabilità della classe predetta",
    buckets=[0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0],
)

# Carichiamo il modello una sola volta all'avvio dell'applicazione
sentiment_model = pipeline("sentiment-analysis", model=MODEL_NAME, revision=MODEL_REVISION, top_k=None)


class TextData(BaseModel):
    text: str


# Applichiamo un preprocessing come consigliato dalla model card
def preprocess(text):
    text = re.sub(r"@\w+", "@user", text)  # Le menzioni diventano @user
    text = re.sub(r"https?://\S+", "http", text)  # I link diventano http
    return text


# Definiamo l'endpoint per l'health check
@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME, "revision": MODEL_REVISION}  # Server partito e modello caricato


# Prometheus legge questo indirizzo ad intervalli regolari per raccogliere le metriche
@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


# Definiamo l'endpoint per l'uso del modello in predizione
@app.post("/predict")
def predict(data: TextData):
    start = time.time()

    if data.text.strip() == "":
        REQUESTS.labels(status="400").inc()
        raise HTTPException(status_code=400, detail="Il testo non può essere vuoto")

    if len(data.text) > MAX_TEXT_CHARS:
        REQUESTS.labels(status="400").inc()
        raise HTTPException(status_code=400, detail=f"Il testo non può superare {MAX_TEXT_CHARS} caratteri")

    TEXT_LENGTH.observe(len(data.text))
    text = preprocess(data.text)

    # Se il modello non riesce a predire, ritorniamo un errore 500
    try:
        results = sentiment_model([text], truncation=True, max_length=512)[0]
    except Exception as e:
        REQUESTS.labels(status="500").inc()
        raise HTTPException(status_code=500, detail=f"Errore nella predizione: {str(e)}")

    # La predizione del modello torna le 3 classi con rispettiva probabilità
    probabilities = {}
    best_label = ""
    best_score = 0.0

    # Scegliamo la predizione corretta in base allo score assegnato dal modello
    for result in results:
        probabilities[result["label"]] = result["score"]
        if result["score"] > best_score:
            best_score = result["score"]
            best_label = result["label"]

    PREDICTIONS.labels(label=best_label).inc()
    CONFIDENCE.observe(best_score)
    REQUESTS.labels(status="200").inc()
    LATENCY.observe(time.time() - start)

    return {
        "label": best_label,
        "score": best_score,
        "probabilities": probabilities,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
