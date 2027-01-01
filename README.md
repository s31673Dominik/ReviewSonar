# ReviewSonar

**Aplikacja MLOps do automatycznej analizy sentymentu opinii tekstowych.**

ReviewSonar to aplikacja wykorzystująca uczenie maszynowe do klasyfikowania opinii jako pozytywnych lub negatywnych. Projekt demonstruje kompletny proces MLOps: od przygotowania i trenowania modelu, przez testowanie i konteneryzację, aż po automatyczne wdrażanie aplikacji w chmurze Azure.

## Demo

- **Działająca aplikacja:** https://ca-reviewsonar.icypebble-c06462ce.polandcentral.azurecontainerapps.io
- **Repozytorium GitHub:** https://github.com/s31673Dominik/ReviewSonar
- **Obraz Docker (GHCR):** https://github.com/s31673Dominik/ReviewSonar/pkgs/container/reviewsonar

## Funkcjonalności

Aplikacja udostępnia trzy główne sekcje.

### 1. Analiza opinii

- Wprowadzanie tekstu opinii.
- Automatyczna klasyfikacja sentymentu.
- Określenie wyniku jako pozytywny lub negatywny.
- Prezentacja poziomu pewności przewidywania.

### 2. Analiza CSV

- Wczytywanie plików CSV zawierających opinie.
- Automatyczna analiza wielu tekstów.
- Prezentacja wyników klasyfikacji.
- Możliwość pobrania wyników analizy.

### 3. Wydajność modelu

- Prezentacja podstawowych metryk modelu.
- Accuracy, Precision, Recall i F1-score.
- Wizualizacja wyników jakości modelu.

## Model uczenia maszynowego

Do klasyfikacji sentymentu wykorzystano model oparty na dwóch rozwiązaniach:

- **TF-IDF** – przekształca tekst na reprezentację numeryczną, uwzględniającą znaczenie słów.
- **Logistic Regression** – klasyfikuje opinie na podstawie przygotowanej reprezentacji tekstu.

### Dane treningowe

Model został wytrenowany na zbiorze recenzji filmowych IMDb (`stanfordnlp/imdb`).

- 25 000 opinii treningowych.
- 25 000 opinii testowych.
- Dwie klasy: pozytywna i negatywna.

### Wyniki modelu

Model osiąga około 90% skuteczności na zbiorze testowym.

W aplikacji prezentowane są następujące metryki:

- Accuracy
- Precision
- Recall
- F1-score

Wartość pewności oznacza prawdopodobieństwo przewidywane przez model, a nie gwarancję poprawności wyniku.

Model został wytrenowany na recenzjach filmowych IMDb, dlatego jego przewidywania dla innych rodzajów tekstów mogą być mniej dokładne.

## Architektura MLOps

Projekt wykorzystuje automatyczny proces CI/CD, który obejmuje testowanie, budowanie obrazu Docker, publikowanie go w GitHub Container Registry oraz wdrażanie aplikacji w Azure Container Apps.

### Wykorzystane technologie

| Technologia | Zastosowanie |
|---|---|
| Python | Główny język programowania |
| Streamlit | Interfejs użytkownika |
| scikit-learn | Model uczenia maszynowego |
| pandas | Przetwarzanie danych |
| NumPy | Operacje numeryczne |
| joblib | Zapis i odczyt modelu |
| pytest | Testy jednostkowe |
| Docker | Konteneryzacja aplikacji |
| GitHub | Repozytorium kodu |
| GitHub Actions | Automatyzacja CI/CD |
| GitHub Container Registry | Przechowywanie obrazów Docker |
| Microsoft Azure | Środowisko chmurowe |
| Azure Container Apps | Uruchamianie aplikacji |
| Terraform | Infrastruktura jako kod |
| OpenID Connect (OIDC) | Uwierzytelnianie CI/CD w Azure |

### Proces CI/CD

Po przesłaniu zmian do gałęzi `main` uruchamiany jest następujący proces:

1. GitHub Actions pobiera kod źródłowy.
2. Instalowane są zależności projektu.
3. Uruchamiane są testy jednostkowe.
4. Po poprawnym przejściu testów budowany jest obraz Docker.
5. Obraz jest publikowany w GitHub Container Registry (GHCR).
6. GitHub Actions uwierzytelnia się w Azure przy użyciu OpenID Connect (OIDC).
7. Nowa wersja obrazu zostaje wdrożona do Azure Container Apps.

W przypadku niepowodzenia testów kolejne etapy wdrażania nie są wykonywane.

### Schemat procesu

```mermaid
flowchart TD
    A["Kod źródłowy"] --> B["GitHub"]
    B --> C["GitHub Actions"]
    C --> D["Testy automatyczne"]
    D --> E["Budowanie obrazu Docker"]
    E --> F["GitHub Container Registry"]
    F --> G["Logowanie OIDC"]
    G --> H["Azure Container Apps"]
    H --> I["Działająca aplikacja"]
```

## Infrastruktura chmurowa

Aplikacja jest wdrożona w Microsoft Azure przy użyciu usługi Azure Container Apps.

Infrastruktura została przygotowana z wykorzystaniem Terraform.

### Utworzone zasoby

| Zasób | Nazwa |
|---|---|
| Resource Group | `rg-reviewsonar` |
| Container Apps Environment | `cae-reviewsonar` |
| Container App | `ca-reviewsonar` |

### Konfiguracja aplikacji

- Region: Poland Central.
- Źródło obrazu: GitHub Container Registry.
- Port aplikacji: 8501.
- CPU: 0.5 vCPU.
- Pamięć: 1 GiB.
- Minimalna liczba replik: 0.
- Maksymalna liczba replik: 1.

Minimalna liczba replik równa zero pozwala ograniczyć zużycie zasobów, gdy aplikacja nie jest używana.

### Terraform

Konfiguracja infrastruktury znajduje się w katalogu `infra/terraform`.

Terraform umożliwia deklaratywne definiowanie zasobów Azure i zarządzanie infrastrukturą na podstawie plików konfiguracyjnych.

## Struktura projektu

```text
ReviewSonar/
│
├── app/
│   └── main.py
│
├── data/
│
├── models/
│   ├── sentiment_model.joblib
│   └── metrics.json
│
├── scripts/
│   ├── train_model.py
│   └── check_predictions.py
│
├── src/
│   └── sentiment_model.py
│
├── tests/
│   └── test_sentiment_model.py
│
├── infra/
│   └── terraform/
│       ├── main.tf
│       ├── variables.tf
│       └── .terraform.lock.hcl
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── Dockerfile
├── .dockerignore
├── .gitignore
├── requirements.txt
└── README.md
```

## Uruchomienie lokalne

### Wymagania

- Python 3.13
- Git

### Instalacja

Sklonuj repozytorium:

```powershell
git clone https://github.com/s31673Dominik/ReviewSonar.git
cd ReviewSonar
```

Utwórz środowisko wirtualne:

```powershell
python -m venv .venv
```

Zainstaluj zależności:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Uruchom aplikację:

```powershell
.venv\Scripts\python.exe -m streamlit run app/main.py
```

Aplikacja będzie dostępna pod adresem:

```text
http://localhost:8501
```

## Uruchomienie przez Docker

Zbuduj obraz:

```powershell
docker build -t reviewsonar .
```

Uruchom kontener:

```powershell
docker run -d -p 8501:8501 --name reviewsonar-app reviewsonar
```

Aplikacja będzie dostępna pod adresem:

```text
http://localhost:8501
```

Zatrzymanie kontenera:

```powershell
docker stop reviewsonar-app
```

Usunięcie kontenera:

```powershell
docker rm reviewsonar-app
```

## Testy

Projekt wykorzystuje pytest do automatycznego sprawdzania poprawności działania modelu.

Uruchomienie testów:

```powershell
python -m pytest -v
```

Testy obejmują między innymi:

- Trenowanie modelu.
- Zapisywanie i wczytywanie modelu.
- Przewidywanie sentymentu.
- Obsługę danych wejściowych.
- Poprawność działania poszczególnych funkcji modelu.

Testy są również automatycznie uruchamiane przez GitHub Actions przy zmianach w repozytorium.

## Bezpieczeństwo

Automatyczne wdrażanie do Azure wykorzystuje OpenID Connect (OIDC).

Dzięki temu GitHub Actions może uwierzytelniać się w Azure bez przechowywania haseł ani długoterminowych sekretów dostępowych do Azure.

Dane konfiguracyjne infrastruktury i lokalne pliki stanu Terraform nie są przechowywane w repozytorium.

## Autor

**Dominik Gontarz**

Projekt zrealizowany w ramach przedmiotu Środowiska uruchomieniowe AutoML (SUML) na Polsko-Japońskiej Akademii Technik Komputerowych.