import pandas as pd
import requests
import mlflow
from sklearn.metrics import accuracy_score, f1_score

BASE_URL = "http://127.0.0.1:8000"
N_SAMPLES = 400
RANDOM_SEED = None  # Prendiamo esempi diversi ad ogni esecuzione

# Controllo che il servizio sia attivo
response = requests.get(f"{BASE_URL}/health")

if response.status_code == 200:
    health = response.json()
    print(health)
else:
    print(f"Errore nel controllo dello stato del servizio: {response.status_code} \n {response.json()}")

# Prendiamo un numero di frasi dal CSV generato in precedenza
df = pd.read_csv("data/text_samples.csv")
df = df.sample(n=N_SAMPLES, random_state=RANDOM_SEED)

real_labels = []
predicted_labels = []
errors = 0

# Ogni esempio viene valutato con una chiamata all'API
for index, row in df.iterrows():
    data = {"text": row["text"]}
    response = requests.post(f"{BASE_URL}/predict", json=data)

    if response.status_code == 200:
        real_labels.append(row["label_name"])
        predicted_labels.append(response.json()["label"])
    else:
        errors += 1
        print(f"Errore: {response.json()}")

accuracy = accuracy_score(real_labels, predicted_labels)
f1 = f1_score(real_labels, predicted_labels, average="macro")

print(f"Esempi processati: {N_SAMPLES}")
print(f"Chiamate fallite: {errors}")
print(f"Accuracy: {accuracy:.3f}")
print(f"F1 macro: {f1:.3f}")

# Registro l'esecuzione in mlflow
mlflow.set_experiment("sentiment-analysis")

with mlflow.start_run(run_name="api-evaluation"):
    mlflow.log_param("model_name", health["model"])
    mlflow.log_param("model_revision", health["revision"])
    mlflow.log_param("dataset", "tweet_eval/sentiment")
    mlflow.log_param("n_samples", N_SAMPLES)
    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("f1_macro", f1)
    mlflow.log_metric("api_errors", errors)
