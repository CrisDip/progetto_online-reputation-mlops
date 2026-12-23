import mlflow
import mlflow.transformers
from transformers import pipeline
import os
import shutil

MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"
MODEL_REVISION = "3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7"

model = pipeline("sentiment-analysis", model=MODEL_NAME, revision=MODEL_REVISION)

mlflow.set_experiment("sentiment-analysis")

with mlflow.start_run(run_name="log-model"):
    mlflow.log_param("model_name", MODEL_NAME)

    # Registriamo il modello per generare requirements.txt tramite mlflow
    model_info = mlflow.transformers.log_model(
        transformers_model=model,
        name="model",
    )

# Recupero il requirements.txt generato da mlflow
requirements_path = mlflow.pyfunc.get_model_dependencies(model_info.model_uri)

# Lo copiamo in una cartella del progetto, che metteremo nel repo
os.makedirs("mlflow_requirements", exist_ok=True)
shutil.copy(requirements_path, "mlflow_requirements/requirements.txt")

print("Requirements salvati in mlflow_requirements/requirements.txt")
with open("mlflow_requirements/requirements.txt") as f:
    print(f.read())
