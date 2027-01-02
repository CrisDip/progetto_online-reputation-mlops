# Monitoraggio della reputazione online con una pipeline MLOps di sentiment analysis

Servizio di sentiment analysis (negativo, neutro, positivo) esposto con FastAPI, con test, CI/CD, monitoraggio (Prometheus e Grafana) e orchestrazione (Airflow).
Modello usato per inferenza: "cardiffnlp/twitter-roberta-base-sentiment-latest" (revision fissata in "app/main.py").

## Requisiti

- Python 3.14
- Docker con Compose v2 (almeno 15Gb di spazio libero per eseguire lo stack completo, indicativo)

## Installazione 

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

Al primo avvio il modello viene scaricato da Hugging Face

## API

```bash
python app/main.py
```

Disponibile su "http://localhost:8000"

Endpoint disponibili:

- /health: tramite GET --> espone stato del servizio
- /predict: tramite POST --> dove avviene l'inferenza per predire il sentimenti di un testo
- /metrics: tramite GET --> espone le metriche per Prometheus

Esempio per una prova:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "I love this product!"}'
```

Il testo deve essere non vuoto e di massimo 1000 caratteri (altrimenti errore 400).

## Valutazione del modello

Con l'API attiva:

```bash
python scripts/inference_post.py
```

Invia alla API un campione casuale di `data/text_samples.csv` (dataset pubblico `tweet_eval`) e calcola accuracy e F1. Il dataset di prova si rigenera con:

```bash
python scripts/create_text_samples.py
```

I risultati sono tracciati con mlflow:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

## Test e qualità del codice

```bash
pytest -v
ruff check .
ruff format --check .
```

## Docker

Immagine costruita in locale:

```bash
docker build -t sentiment-api .
docker run --rm -p 8000:8000 sentiment-api
```

Immagine pubblicata:

```bash
docker run --rm -p 8000:8000 ghcr.io/crisdip/progetto_online-reputation-mlops:latest
```

## Monitoraggio (API, Prometheus, Grafana)

```bash
cp .env.example .env    # impostare GRAFANA_ADMIN_PASSWORD
docker compose up -d
```

Servizi disponibili:

- API: http://localhost:8000
- Prometheus: http://localhost:9090
- Grafana: http://localhost:3000

La dashboard "Sentiment API - Monitoraggio" e l'alert `ServizioSpento` sono caricati in automatico da `monitoring/grafana/provisioning/`. Per generare traffico: `python scripts/inference_post.py`.

```bash
docker compose down
```

## Orchestrazione (Airflow)

```bash
docker compose --profile airflow up -d
docker compose --profile airflow exec airflow cat /opt/airflow/simple_auth_manager_passwords.json.generated
```

Interfaccia su http://localhost:8080 (utente `admin`, password dal comando sopra). Il DAG `sentiment_monitoring` si avvia a mano con **Trigger**; il parametro `simulate_drift` simula un calo di qualità del modello e fa partire il ramo di riaddestramento.

```bash
docker compose --profile airflow down
```

## CI/CD

Workflow GitHub Actions in `.github/workflows/ci-cd.yaml`:

- `test`: `ruff` e `pytest`, a ogni push e pull request
- `build-and-push`: build dell'immagine a ogni push; pubblicazione su `ghcr.io` solo dal ramo `main`

## Note

- Il disco di un Codespace (32 GB) si riempie facilmente con lo stack completo: `docker builder prune -f` libera la cache di build.
- Il file `.env` non è nel repository.
- Il comando per la password di Airflow funziona dopo che il contenitore è partito del tutto: se il file non c'è ancora, aspetta circa un minuto e riprova.