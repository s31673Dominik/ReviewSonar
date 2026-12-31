import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.sentiment_model import SentimentModel


def main():
    model = SentimentModel()
    model.load(PROJECT_ROOT / "models" / "sentiment_model.joblib")

    examples = [
        "This product is absolutely amazing. I love it!",
        "This is the worst product I have ever bought. Terrible quality.",
        "The product arrived yesterday. It works as expected.",
    ]

    print("=" * 60)
    print("ReviewSonar - przykladowa analiza opinii")
    print("=" * 60)

    for text in examples:
        result = model.predict(text)

        print(f"\nOpinia: {text}")
        print(f"Sentyment: {result['sentiment']}")
        print(f"Pewność: {result['confidence_percent']}%")
        print("-" * 60)


if __name__ == "__main__":
    main()
