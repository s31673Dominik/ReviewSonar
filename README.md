# ReviewSonar

ReviewSonar to aplikacja do analizy sentymentu opinii. Model klasyfikuje tekst jako pozytywny albo negatywny, a wyniki można sprawdzić pojedynczo lub dla pliku CSV.

## Technologie

- Python
- Streamlit
- pandas
- scikit-learn
- TF-IDF i Logistic Regression
- Plotly

## Uruchomienie aplikacji

1. Utwórz i aktywuj środowisko wirtualne.
2. Zainstaluj biblioteki:

   ```bash
   pip install -r requirements.txt
   ```

3. Uruchom aplikację z głównego katalogu projektu:

   ```bash
   streamlit run app/main.py
   ```

Aplikacja korzysta z wytrenowanego modelu w `models/sentiment_model.joblib` oraz metryk zapisanych w `models/metrics.json`.

## Trening modelu

Aby ponownie wytrenować model na zbiorze IMDb i zapisać jego metryki, uruchom:

```bash
python scripts/train_model.py
```

Pierwsze uruchomienie treningu wymaga pobrania zbioru danych z Hugging Face.

## Przykładowe predykcje

Skrypt do sprawdzenia kilku przykładowych opinii:

```bash
python scripts/check_predictions.py
```

## Ważna informacja

Model został wytrenowany na recenzjach filmowych IMDb. Może analizować teksty opinii produktowych, ale nie był trenowany na specjalistycznym zbiorze recenzji produktów. Wynik modelu jest przewidywaniem, a nie gwarancją poprawności.
