from datetime import datetime
from airflow.decorators import task
from airflow import DAG
from airflow.operators.empty import EmptyOperator

ACCURACY_TRESHOLD = 0.65  # Soglia minima di accuracy sotto la quale il modello va riaddestrato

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
        print("Controllo che l'API sia up & running")
        return "ok"

    service_check_task = service_check()

    @task()
    def gather_data():
        print("Raccolta di un nuovo lotto di testi")
        return {"path": "path/to/lotto.csv", "n_raws": 200}

    gather_data_task = gather_data()

    @task()
    def model_evaluation(lotto):
        print(f"Valutazione del modello sul lotto {lotto['path']}")
        return {"accuracy": 0.72, "f1": 0.73, "n": lotto["n_raws"]}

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
