import re
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import pipeline

MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"
MODEL_REVISION = "3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7" # Versione esatta del modello su HuggingFace che stiamo usando qui
MAX_TEXT_CHARS = 1000 # Lunghezza massima del testo accettato in caratteri

app = FastAPI()

# Carichiamo il modello una sola volta all'avvio dell'applicazione
sentiment_model = pipeline("sentiment-analysis", 
                            model=MODEL_NAME,
                            revision=MODEL_REVISION, 
                            top_k=None)

class TextData(BaseModel):
    text: str

# Applichiamo un preprocessing come consigliato dalla model card
def preprocess(text):
    text = re.sub(r"@\w+", "@user", text) # Le menzioni diventano @user
    text = re.sub(r"https?://\S+", "http", text) # I link diventano http
    return text

# Definiamo l'endpoint per l'health check
@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME, "revision": MODEL_REVISION} # Server partito e modello caricato

# Definiamo l'endpoint per l'uso del modello in predizione
@app.post("/predict")
def predict(data: TextData):
    if data.text.strip() == "":
        raise HTTPException(status_code=400, detail="Il testo non può essere vuoto")

    if len(data.text) > MAX_TEXT_CHARS:
        raise HTTPException(status_code=400, 
                            detail=f"Il testo non può superare {MAX_TEXT_CHARS} caratteri")

    text = preprocess(data.text)

    results = sentiment_model([text], truncation=True, max_length=512)[0]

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

    return {
        "label": best_label,
        "score": best_score,
        "probabilities": probabilities,
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)