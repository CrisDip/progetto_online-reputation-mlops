import os
from datasets import load_dataset

RANDOM_SEED = 42
N_SAMPLES = 2000

dataset = load_dataset("cardiffnlp/tweet_eval", "sentiment", split="test")

# Uso il seed per garantire riproducibilità alla scelta delle frasi
dataset = dataset.shuffle(seed=RANDOM_SEED)
dataset = dataset.select(range(N_SAMPLES))

df = dataset.to_pandas()

# Mappo il valore dell'etichetta con il numero
df["label_name"] = df["label"].map({0: "negative", 1: "neutral", 2: "positive"})

# Salvo i campioni in un CSV
os.makedirs("data", exist_ok=True)
df.to_csv("data/text_samples.csv")

print(df["label_name"].value_counts())
print("Campione salvato in text_samples.csv")
