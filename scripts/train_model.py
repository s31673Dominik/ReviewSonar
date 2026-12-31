import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from datasets import load_dataset
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.sentiment_model import SentimentModel


MODEL_PATH = PROJECT_ROOT / "models" / "sentiment_model.joblib"
METRICS_PATH = PROJECT_ROOT / "models" / "metrics.json"


def main():
    print("=" * 60)
    print("ReviewSonar - trening modelu analizy sentymentu")
    print("=" * 60)

    print("\n[1/4] Pobieranie zbioru IMDb...")

    dataset = load_dataset("stanfordnlp/imdb")

    train_texts = dataset["train"]["text"]
    train_labels = [
        "negative" if label == 0 else "positive"
        for label in dataset["train"]["label"]
    ]

    test_texts = dataset["test"]["text"]
    test_labels = [
        "negative" if label == 0 else "positive"
        for label in dataset["test"]["label"]
    ]

    print(f"Liczba opinii treningowych: {len(train_texts)}")
    print(f"Liczba opinii testowych: {len(test_texts)}")

    print("\n[2/4] Trenowanie modelu TF-IDF + Logistic Regression...")

    model = SentimentModel()
    model.train(train_texts, train_labels)

    print("\n[3/4] Ocena modelu na danych testowych...")

    predictions = model.pipeline.predict(test_texts)

    accuracy = accuracy_score(test_labels, predictions)
    precision = precision_score(test_labels, predictions, pos_label="positive")
    recall = recall_score(test_labels, predictions, pos_label="positive")
    f1 = f1_score(test_labels, predictions, pos_label="positive")

    report = classification_report(
        test_labels,
        predictions,
        labels=["negative", "positive"],
        output_dict=True,
        zero_division=0,
    )

    matrix = confusion_matrix(
        test_labels,
        predictions,
        labels=["negative", "positive"],
    )

    metrics = {
        "dataset": "IMDb Movie Reviews",
        "model": "TF-IDF + Logistic Regression",
        "train_samples": len(train_texts),
        "test_samples": len(test_texts),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
    }

    print(f"\nAccuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")

    print("\nRaport klasyfikacji:")
    print(classification_report(
        test_labels,
        predictions,
        labels=["negative", "positive"],
        zero_division=0,
    ))

    print("\n[4/4] Zapisywanie modelu i metryk...")

    model.save(MODEL_PATH)

    with METRICS_PATH.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4, ensure_ascii=False)

    print(f"\nModel zapisany: {MODEL_PATH}")
    print(f"Metryki zapisane: {METRICS_PATH}")
    print("\nTrening zakończony pomyślnie.")


if __name__ == "__main__":
    main()
