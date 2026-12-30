from datetime import datetime
from airflow.decorators import task
from airflow import DAG
from airflow.operators.empty import EmptyOperator
import os
import pandas as pd
import requests

ACCURACY_TRESHOLD = 0.65  # Soglia minima di accuracy sotto la quale il modello va riaddestrato

API_URL = os.environ.get("API_URL", "http://api:8000")  # URL del servizio API per i task di Airflow

# Definiamo i percorsi dentro il container di Airflow
AIRFLOW_HOME = os.environ.get("AIRFLOW_HOME", "/opt/airflow")
DATASET = f"{AIRFLOW_HOME}/data/text_samples.csv"
BATCH_DIR = f"{AIRFLOW_HOME}/batches"

N_TEXT_BATCH = 200  # Numero di testi da raccogliere per ogni batch

with DAG(
    dag_id="sentiment_monitoring",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    schedule="@weekly",
    tags=["sentiment", "mlops"],
) as dag:
    start = EmptyOperator(task_id="start")

    @task()
    def service_check():
        response = requests.get(f"{API_URL}/health", timeout=10)
        response.raise_for_status()  # Solleva un'eccezione se la risposta non è 200 OK
        state = response.json()
        print(f"Servizio attivo: {state}")
        return state
        # print("Controllo che l'API sia up & running")
        # return "ok"

    service_check_task = service_check()

    @task()
    def gather_data():
        # Estraiamo un batch dal dtaset di testi
        df = pd.read_csv(DATASET)
        batch = df.sample(n=N_TEXT_BATCH)

        os.makedevirs(BATCH_DIR, exist_ok=True)
        current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
        batch_path = os.path.join(BATCH_DIR, f"batch_{current_time}.csv")
        batch.to_csv(batch_path, index=False)

        print(f"Batch di testi raccolto e salvato in {batch_path}")
        return {"path": batch_path, "n_raws": len(batch)}  # Passiamo il percorso del file
        # print("Raccolta di un nuovo lotto di testi")
        # return {"path": "path/to/lotto.csv", "n_raws": 200}

    gather_data_task = gather_data()

    @task()
    def model_evaluation(batch):
        print(f"Valutazione del modello sul lotto {batch['path']}")
        return {"accuracy": 0.72, "f1": 0.73, "n": batch["n_raws"]}

    model_evaluation_task = model_evaluation(gather_data_task)

    @task.branch()
    def quality_check(metrics):
        print(f"Accuracy misurata: {metrics['accuracy']}")
        if metrics["accuracy"] < ACCURACY_TRESHOLD:
            return "retrain_model"
        else:
            return "no_retrain"

    quality_check_task = quality_check(model_evaluation_task)

    @task()
    def retrain_model(metrics):
        print(f"Accuracy {metrics['accuracy']} sotto la soglia {ACCURACY_TRESHOLD}, riaddestramento del modello")
        return "new_model_ID"

    retrain_model_task = retrain_model(model_evaluation_task)

    @task()
    def no_retrain(metrics):
        print(f"Accuracy {metrics['accuracy']} sopra la soglia {ACCURACY_TRESHOLD}, nessun riaddestramento necessario")
        return "model_ID"

    no_retrain_task = no_retrain(model_evaluation_task)

    end = EmptyOperator(task_id="end", trigger_rule="none_failed_min_one_success")

    start >> service_check_task >> gather_data_task >> model_evaluation_task >> quality_check_task
    quality_check_task >> [retrain_model_task, no_retrain_task] >> end
