# Usa l'immagine ufficiale di Python 3.14-slim
FROM python:3.14-slim

# I log di python compaiono subito nel terminale senza buffering
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Copia i file requirements.txt nella directory di lavoro
# Finché requirements.txt non cambia, Docker utilizzerà la cache e non reinstallerà torch
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Scarico il modello alla versione fissata dentro l'immagine
# La revision deve coincidere con MODEL_REVISION in app/main.py
RUN python -c "from transformers import pipeline; pipeline('sentiment-analysis', model='cardiffnlp/twitter-roberta-base-sentiment-latest', revision='3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7')"

# Ora il servizion non ha più bisogno della rete
ENV HF_HUB_OFFLINE=1

# Copia il resto del codice nella directory di lavoro
COPY app/ app/

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
