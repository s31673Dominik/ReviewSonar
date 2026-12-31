import pytest

from src.sentiment_model import SentimentModel


@pytest.fixture
def trained_model():
    texts = [
        "This product is amazing and wonderful.",
        "I love this excellent product.",
        "Very good quality and great experience.",
        "This product is terrible and disappointing.",
        "I hate this awful product.",
        "Very bad quality and poor experience."
    ]

    labels = [
        "positive",
        "positive",
        "positive",
        "negative",
        "negative",
        "negative"
    ]

    model = SentimentModel()
    model.train(texts, labels)

    return model


def test_model_can_be_trained(trained_model):
    assert trained_model.is_trained is True


def test_model_can_predict_sentiment(trained_model):
    result = trained_model.predict(
        "This product is excellent and amazing."
    )

    assert result["sentiment"] in ["positive", "negative"]
    assert 0 <= result["confidence"] <= 1
    assert 0 <= result["confidence_percent"] <= 100


def test_prediction_contains_class_probabilities(trained_model):
    result = trained_model.predict("Very good product.")

    assert "positive" in result["probabilities"]
    assert "negative" in result["probabilities"]

    total = sum(result["probabilities"].values())
    assert total == pytest.approx(1.0)


def test_model_rejects_empty_review(trained_model):
    with pytest.raises(ValueError):
        trained_model.predict("")


def test_model_rejects_whitespace_review(trained_model):
    with pytest.raises(ValueError):
        trained_model.predict("   ")


def test_untrained_model_cannot_predict():
    model = SentimentModel()

    with pytest.raises(RuntimeError):
        model.predict("This is a test review.")


def test_model_rejects_different_number_of_texts_and_labels():
    model = SentimentModel()

    with pytest.raises(ValueError):
        model.train(
            ["Good product", "Bad product"],
            ["positive"]
        )


def test_model_requires_both_sentiment_classes():
    model = SentimentModel()

    with pytest.raises(ValueError):
        model.train(
            ["Good product", "Very good product"],
            ["positive", "positive"]
        )


def test_model_can_save_and_load(trained_model, tmp_path):
    model_path = tmp_path / "sentiment_model.joblib"

    trained_model.save(model_path)

    loaded_model = SentimentModel()
    loaded_model.load(model_path)

    assert loaded_model.is_trained is True

    result = loaded_model.predict("This product is amazing.")

    assert result["sentiment"] in ["positive", "negative"]


def test_model_rejects_missing_file(tmp_path):
    model = SentimentModel()
    model_path = tmp_path / "missing_model.joblib"

    with pytest.raises(FileNotFoundError):
        model.load(model_path)


def test_model_can_predict_multiple_reviews(trained_model):
    reviews = [
        "Amazing product.",
        "Terrible quality.",
        "I really like it."
    ]

    results = trained_model.predict_batch(reviews)

    assert len(results) == 3

    for result in results:
        assert result["sentiment"] in ["positive", "negative"]