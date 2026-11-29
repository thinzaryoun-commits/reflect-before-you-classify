import json
import os
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

os.makedirs("results", exist_ok=True)

train_df = pd.read_csv("data/train_sst5.csv")
val_df = pd.read_csv("data/val_sst5.csv")
test_df = pd.read_csv("data/test_sst5.csv")

vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1, 2))
X_train = vectorizer.fit_transform(train_df["sentence"])
X_val = vectorizer.transform(val_df["sentence"])
X_test = vectorizer.transform(test_df["sentence"])

clf = LogisticRegression(max_iter=1000, C=1.0)
clf.fit(X_train, train_df["label"])


def eval_split(X, y):
    preds = clf.predict(X)
    return {
        "n_eval": len(y),
        "accuracy": round(float(accuracy_score(y, preds)), 4),
        "macro_f1": round(float(f1_score(y, preds, average="macro")), 4),
    }


metrics = {
    "model": "TF-IDF + Logistic Regression",
    "task": "sst5_fine_grained",
    "n_train": len(train_df),
    "val": eval_split(X_val, val_df["label"]),
    "test": eval_split(X_test, test_df["label"]),
}

with open("results/baseline_ml_metrics_sst5.json", "w") as f:
    json.dump(metrics, f, indent=2)

print(json.dumps(metrics, indent=2))
