from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


MODEL_PATH = Path("models/sentiment_model.joblib")


class SentimentModel:
    def __init__(self):
        self.pipeline = Pipeline([
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(1, 2),
                    max_features=50000,
                    sublinear_tf=True
                )
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42
                )
            )
        ])

        self.is_trained = False

    def train(self, texts, labels):
        if len(texts) != len(labels):
            raise ValueError("Liczba opinii i etykiet musi być taka sama.")

        if len(texts) < 2:
            raise ValueError("Do treningu potrzebne są co najmniej dwie opinie.")

        if len(set(labels)) < 2:
            raise ValueError("Dane muszą zawierać obie klasy sentymentu.")

        self.pipeline.fit(texts, labels)
        self.is_trained = True

        return self

    def predict(self, text):
        if not self.is_trained:
            raise RuntimeError("Model nie został jeszcze wytrenowany.")

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Opinia nie może być pusta.")

        probabilities = self.pipeline.predict_proba([text])[0]
        classes = self.pipeline.classes_

        best_index = int(np.argmax(probabilities))
        sentiment = str(classes[best_index])
        confidence = float(probabilities[best_index])

        return {
            "sentiment": sentiment,
            "confidence": confidence,
            "confidence_percent": round(confidence * 100, 2),
            "probabilities": {
                str(label): float(probability)
                for label, probability in zip(classes, probabilities)
            }
        }

    def predict_batch(self, texts):
        return [self.predict(text) for text in texts]

    def save(self, path=MODEL_PATH):
        if not self.is_trained:
            raise RuntimeError("Nie można zapisać niewytrenowanego modelu.")

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        joblib.dump(self.pipeline, path)

    def load(self, path=MODEL_PATH):
        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(f"Nie znaleziono modelu: {path}")

        self.pipeline = joblib.load(path)
        self.is_trained = True

        return self
