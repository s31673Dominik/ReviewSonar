import sys
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.sentiment_model import SentimentModel


MODEL_PATH = PROJECT_ROOT / "models" / "sentiment_model.joblib"
METRICS_PATH = PROJECT_ROOT / "models" / "metrics.json"


st.set_page_config(
    page_title="ReviewSonar",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="collapsed",
)


st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --background: #101419;
    --panel: #1A222C;
    --border: #2D3748;
    --blue: #2B6CB0;
    --light-blue: #63A4E8;
    --pink: #C94B6B;
    --text: #E2E8F0;
    --muted: #A0AEC0;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    font-size: 16px;
}

.stApp {
    background-color: var(--background);
    color: var(--text);
}

header[data-testid="stHeader"] {
    background: transparent;
}

#MainMenu, footer {
    visibility: hidden;
}

.block-container {
    max-width: 1100px;
    padding-top: 3rem;
    padding-bottom: 4rem;
}

/* Logo i nazwa aplikacji */

.brand {
    display: flex;
    align-items: center;
    gap: 14px;
    margin-bottom: 42px;
}

.brand-icon {
    width: 48px;
    height: 48px;
    background: #1A2D43;
    border: 1px solid #2B6CB0;
    border-radius: 13px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 27px;
}

.brand-name {
    font-size: 28px;
    font-weight: 800;
    letter-spacing: -0.8px;
    color: #E2E8F0;
}

.brand-subtitle {
    font-size: 14px;
    color: #A0AEC0;
    margin-top: 2px;
}

/* Status modelu */

.status {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    background: #172A25;
    border: 1px solid #285442;
    border-radius: 20px;
    padding: 9px 16px;
    color: #8DD6B0;
    font-size: 14px;
    font-weight: 600;
    margin-bottom: 24px;
}

.status-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #55C58A;
    box-shadow: 0 0 8px #55C58A;
}

/* Nagłówki i opisy */

.hero-title {
    font-size: 42px;
    font-weight: 800;
    letter-spacing: -1.5px;
    color: #E2E8F0;
    margin-bottom: 12px;
}

.hero-description {
    font-size: 17px;
    color: #A0AEC0;
    margin-bottom: 38px;
}

h1 {
    font-size: 34px !important;
}

h2 {
    font-size: 27px !important;
}

h3 {
    font-size: 22px !important;
}

p, label, .stMarkdown {
    font-size: 16px;
    color: #CBD5E0;
}

/* Zakładki aplikacji */

div[data-testid="stTabs"] {
    margin-top: 15px;
}

div[data-testid="stTabs"] button {
    color: #CBD5E0 !important;
    font-size: 16px !important;
    font-weight: 600 !important;
    padding: 15px 22px !important;
    min-height: 55px;
}

div[data-testid="stTabs"] button:hover {
    color: #63A4E8 !important;
}

div[data-testid="stTabs"] button[aria-selected="true"] {
    color: #63A4E8 !important;
    font-weight: 700 !important;
}

div[data-testid="stTabs"] button[aria-selected="false"] {
    color: #CBD5E0 !important;
    opacity: 1 !important;
}

div[data-testid="stTabs"] [data-baseweb="tab-highlight"] {
    background-color: #2B6CB0 !important;
    height: 3px !important;
}

/* Formularz opinii */

.section-label {
    color: #E2E8F0;
    font-size: 18px;
    font-weight: 700;
    margin-bottom: 15px;
}

.review-panel {
    background: #1A222C;
    border: 1px solid #2D3748;
    border-radius: 14px;
    padding: 26px;
    margin-bottom: 22px;
}

.stTextArea textarea {
    background: #101419 !important;
    color: #E2E8F0 !important;
    border: 1px solid #2D3748 !important;
    border-radius: 10px !important;
    font-size: 16px !important;
    padding: 16px !important;
    line-height: 1.6 !important;
}

.stTextArea textarea:focus {
    border-color: #2B6CB0 !important;
    box-shadow: 0 0 0 1px #2B6CB0 !important;
}

.stTextArea textarea::placeholder {
    color: #94A3B8 !important;
    opacity: 1 !important;
}

/* Przyciski */

div.stButton > button,
div[data-testid="stFormSubmitButton"] > button,
div.stDownloadButton > button {
    background: #2B6CB0 !important;
    color: #FFFFFF !important;
    border: 1px solid #2B6CB0 !important;
    border-radius: 9px !important;
    min-height: 50px;
    font-size: 16px !important;
    font-weight: 700 !important;
    transition: all 0.2s ease;
}

div.stButton > button:hover,
div[data-testid="stFormSubmitButton"] > button:hover,
div.stDownloadButton > button:hover {
    background: #347FC7 !important;
    border-color: #347FC7 !important;
    color: #FFFFFF !important;
}

/* Wynik analizy */

.result-panel {
    background: #1A222C;
    border: 1px solid #2D3748;
    border-radius: 14px;
    padding: 28px;
    margin-top: 22px;
}

.result-label {
    font-size: 15px;
    font-weight: 700;
    color: #A0AEC0;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: 14px;
}

.result-positive {
    font-size: 34px;
    font-weight: 800;
    color: #63A4E8;
}

.result-negative {
    font-size: 34px;
    font-weight: 800;
    color: #C94B6B;
}

/* Wskaźnik pewności */

.confidence-value {
    font-size: 34px;
    font-weight: 800;
    color: #E2E8F0;
}

.confidence-track {
    width: 100%;
    height: 13px;
    border-radius: 20px;
    background: #2D3748;
    overflow: hidden;
    margin-top: 16px;
}

.confidence-fill {
    height: 100%;
    border-radius: 20px;
    background: linear-gradient(90deg, #C94B6B 0%, #63A4E8 100%);
}

.confidence-caption {
    color: #A0AEC0;
    font-size: 14px;
    margin-top: 10px;
}

/* Przesyłanie pliku CSV */

div[data-testid="stFileUploader"] {
    background: #1A222C !important;
    border: 1px dashed #63A4E8 !important;
    border-radius: 12px !important;
    padding: 22px !important;
}

div[data-testid="stFileUploader"] label,
div[data-testid="stFileUploader"] p,
div[data-testid="stFileUploader"] span {
    color: #E2E8F0 !important;
    font-size: 16px !important;
    font-weight: 500 !important;
    opacity: 1 !important;
}

div[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] {
    background: #1A222C !important;
    border: 1px dashed #63A4E8 !important;
}

/* Instrukcja przesyłania pliku */

div[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzoneInstructions"] {
    color: #E2E8F0 !important;
    font-size: 16px !important;
    font-weight: 600 !important;
    opacity: 1 !important;
}

/* Informacja o limicie rozmiaru i formacie pliku */

div[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzoneInstructions"] small {
    display: block !important;
    color: #CBD5E0 !important;
    font-size: 14px !important;
    font-weight: 500 !important;
    opacity: 1 !important;
}

/* Nie wyświetlaj dodatkowego tekstu podpowiedzi */

div[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzoneInstructions"]::after {
    content: none !important;
    display: none !important;
}

/* Przycisk wyboru pliku */

div[data-testid="stFileUploader"] button {
    background: #2B6CB0 !important;
    color: #FFFFFF !important;
    border: 1px solid #63A4E8 !important;
    border-radius: 8px !important;
    font-size: 16px !important;
    font-weight: 700 !important;
    min-height: 44px !important;
    opacity: 1 !important;
}

div[data-testid="stFileUploader"] button:hover {
    background: #347FC7 !important;
    color: #FFFFFF !important;
    border-color: #63A4E8 !important;
}

div[data-testid="stFileUploader"] button span {
    color: #FFFFFF !important;
}

/* Informacje o wybranym pliku */

div[data-testid="stFileUploader"] section {
    color: #E2E8F0 !important;
}

div[data-testid="stFileUploader"] small {
    color: #CBD5E0 !important;
    font-size: 14px !important;
    opacity: 1 !important;
}

/* Wybór kolumny z opiniami */

div[data-testid="stSelectbox"] label {
    color: #E2E8F0 !important;
    font-size: 16px !important;
    font-weight: 600 !important;
}

div[data-baseweb="select"] {
    font-size: 16px !important;
}

/* Metryki modelu */

[data-testid="stMetric"] {
    background: #1A222C;
    border: 1px solid #2D3748;
    border-radius: 12px;
    padding: 20px;
}

[data-testid="stMetricLabel"] {
    color: #A0AEC0 !important;
    font-size: 15px !important;
}

[data-testid="stMetricValue"] {
    color: #E2E8F0 !important;
    font-size: 29px !important;
}

/* Tabele z wynikami */

[data-testid="stDataFrame"] {
    border: 1px solid #2D3748;
    border-radius: 10px;
    overflow: hidden;
}

/* Wykresy i dodatkowe informacje */

[data-testid="stPlotlyChart"] {
    background: #1A222C;
    border: 1px solid #2D3748;
    border-radius: 12px;
    padding: 12px;
}

div[data-testid="stExpander"] {
    background: #1A222C;
    border: 1px solid #2D3748;
    border-radius: 10px;
}

div[data-testid="stExpander"] summary {
    color: #E2E8F0 !important;
    font-size: 16px !important;
}

.stCaption {
    color: #A0AEC0 !important;
    font-size: 14px !important;
}

/* Stopka aplikacji */

.footer {
    border-top: 1px solid #2D3748;
    margin-top: 65px;
    padding-top: 22px;
    color: #94A3B8;
    font-size: 14px;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    model = SentimentModel()
    model.load(MODEL_PATH)
    return model


@st.cache_data
def load_metrics():
    with METRICS_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def predict_reviews(model, reviews):
    probabilities = model.pipeline.predict_proba(reviews)
    classes = model.pipeline.classes_

    results = []

    for review, row in zip(reviews, probabilities):
        index = row.argmax()

        results.append({
            "Opinia": review,
            "Sentyment": (
                "Pozytywny"
                if str(classes[index]) == "positive"
                else "Negatywny"
            ),
            "Pewność": round(float(row[index]) * 100, 2),
        })

    return pd.DataFrame(results)


model = load_model()
metrics = load_metrics()


st.markdown("""
<div class="brand">
    <div class="brand-icon">⌕</div>
    <div>
        <div class="brand-name">ReviewSonar</div>
        <div class="brand-subtitle">Inteligentna analiza opinii</div>
    </div>
</div>

<div class="status">
    <span class="status-dot"></span>
    Model online
</div>

<div class="hero-title">Analiza opinii produktowych</div>
<div class="hero-description">
    Wykorzystaj sztuczną inteligencję do analizy sentymentu opinii.
</div>
""", unsafe_allow_html=True)


tab_review, tab_batch, tab_performance = st.tabs([
    "Analiza opinii",
    "Analiza CSV",
    "Wydajność modelu",
])


with tab_review:
    st.markdown(
        '<div class="section-label">Wprowadź opinię</div>',
        unsafe_allow_html=True,
    )

    with st.form("review_form"):
        review = st.text_area(
            "Treść opinii",
            placeholder="This product is amazing. I really love it!",
            height=170,
            label_visibility="collapsed",
        )

        submitted = st.form_submit_button(
            "Analizuj sentyment",
            use_container_width=True,
        )

    if submitted:
        if not review.strip():
            st.warning("Wprowadź opinię przed rozpoczęciem analizy.")
        else:
            result = model.predict(review)

            sentiment = result["sentiment"]
            confidence = result["confidence_percent"]

            result_class = (
                "result-positive"
                if sentiment == "positive"
                else "result-negative"
            )

            sentiment_name = (
                "Pozytywny"
                if sentiment == "positive"
                else "Negatywny"
            )

            st.markdown(f"""
            <div class="result-panel">
                <div class="result-label">Sentyment</div>
                <div class="{result_class}">
                    {sentiment_name}
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown(
                f"""
                <div class="result-panel">
                    <div class="result-label">Pewność przewidywania</div>
                    <div class="confidence-value">{confidence:.1f}%</div>
                    <div class="confidence-track">
                        <div class="confidence-fill" style="width: {confidence}%;"></div>
                    </div>
                    <div class="confidence-caption">
                        Pewność przewidywania modelu
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            with st.expander("Zobacz prawdopodobieństwo obu klas"):
                probability_data = pd.DataFrame({
                    "Sentyment": [
                        "Pozytywny"
                        if key == "positive"
                        else "Negatywny"
                        for key in result["probabilities"].keys()
                    ],
                    "Prawdopodobieństwo": [
                        value * 100
                        for value in result["probabilities"].values()
                    ],
                })

                fig = px.bar(
                    probability_data,
                    x="Sentyment",
                    y="Prawdopodobieństwo",
                    color="Sentyment",
                    color_discrete_map={
                        "Pozytywny": "#63A4E8",
                        "Negatywny": "#C94B6B",
                    },
                    range_y=[0, 100],
                    text_auto=".1f",
                )

                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="#1A222C",
                    plot_bgcolor="#1A222C",
                    font=dict(size=16, color="#E2E8F0"),
                    showlegend=False,
                    yaxis_title="Prawdopodobieństwo (%)",
                    xaxis_title="",
                    margin=dict(l=10, r=10, t=20, b=10),
                )

                st.plotly_chart(fig, use_container_width=True)


with tab_batch:
    st.markdown("### Analiza wielu opinii")
    st.write("Prześlij plik CSV zawierający opinie do analizy.")

    uploaded_file = st.file_uploader(
        "Wybierz plik CSV",
        type=["csv"],
    )

    if uploaded_file is not None:
        try:
            dataframe = pd.read_csv(uploaded_file)

            if dataframe.empty:
                st.warning("Plik nie zawiera danych.")
            else:
                st.markdown("#### Podgląd danych")

                st.dataframe(
                    dataframe.head(10),
                    use_container_width=True,
                )

                text_columns = [
                    column
                    for column in dataframe.columns
                    if dataframe[column].dtype == "object"
                ]

                if not text_columns:
                    st.error("Nie znaleziono kolumny tekstowej.")
                else:
                    selected_column = st.selectbox(
                        "Wybierz kolumnę zawierającą opinie",
                        text_columns,
                    )

                    if st.button(
                        "Analizuj plik CSV",
                        use_container_width=True,
                    ):
                        reviews = (
                            dataframe[selected_column]
                            .dropna()
                            .astype(str)
                            .tolist()
                        )

                        reviews = [
                            review for review in reviews
                            if review.strip()
                        ]

                        if not reviews:
                            st.warning("Nie znaleziono poprawnych opinii.")
                        else:
                            with st.spinner("Analizowanie opinii..."):
                                results = predict_reviews(model, reviews)

                            st.session_state["batch_results"] = results

                    if "batch_results" in st.session_state:
                        results = st.session_state["batch_results"]

                        positive = int(
                            (results["Sentyment"] == "Pozytywny").sum()
                        )

                        negative = int(
                            (results["Sentyment"] == "Negatywny").sum()
                        )

                        st.divider()
                        st.markdown("### Podsumowanie analizy")

                        col1, col2, col3 = st.columns(3)

                        col1.metric("Wszystkie opinie", len(results))
                        col2.metric("Pozytywne", positive)
                        col3.metric("Negatywne", negative)

                        st.markdown("### Wyniki analizy")

                        st.dataframe(
                            results,
                            use_container_width=True,
                            hide_index=True,
                        )

                        chart_data = pd.DataFrame({
                            "Sentyment": ["Pozytywne", "Negatywne"],
                            "Liczba opinii": [positive, negative],
                        })

                        fig = px.pie(
                            chart_data,
                            names="Sentyment",
                            values="Liczba opinii",
                            hole=0.6,
                            color="Sentyment",
                            color_discrete_map={
                                "Pozytywne": "#63A4E8",
                                "Negatywne": "#C94B6B",
                            },
                        )

                        fig.update_layout(
                            template="plotly_dark",
                            paper_bgcolor="#101419",
                            font=dict(size=16, color="#E2E8F0"),
                        )

                        st.plotly_chart(fig, use_container_width=True)

                        st.download_button(
                            "Pobierz wyniki analizy CSV",
                            data=results.to_csv(
                                index=False
                            ).encode("utf-8-sig"),
                            file_name="reviewsonar_wyniki.csv",
                            mime="text/csv",
                            use_container_width=True,
                        )

        except Exception as error:
            st.error(f"Nie udało się przetworzyć pliku: {error}")


with tab_performance:
    st.markdown("### Wydajność modelu")
    st.write("Wyniki oceny modelu na zbiorze testowym IMDb.")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
    col2.metric("Precision", f"{metrics['precision'] * 100:.2f}%")
    col3.metric("Recall", f"{metrics['recall'] * 100:.2f}%")
    col4.metric("F1-score", f"{metrics['f1_score'] * 100:.2f}%")

    st.divider()

    st.markdown("### Raport klasyfikacji")

    report = metrics["classification_report"]

    report_data = pd.DataFrame({
        "Klasa": ["Negatywna", "Pozytywna"],
        "Precision": [
            report["negative"]["precision"],
            report["positive"]["precision"],
        ],
        "Recall": [
            report["negative"]["recall"],
            report["positive"]["recall"],
        ],
        "F1-score": [
            report["negative"]["f1-score"],
            report["positive"]["f1-score"],
        ],
    })

    st.dataframe(
        report_data.style.format({
            "Precision": "{:.3f}",
            "Recall": "{:.3f}",
            "F1-score": "{:.3f}",
        }),
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "Pewność oznacza prawdopodobieństwo przewidywane przez model, "
        "a nie gwarancję poprawności wyniku. "
        "Model został wytrenowany na recenzjach filmowych IMDb."
    )


st.markdown("""
<div class="footer">
    ReviewSonar · Inteligentna analiza opinii
</div>
""", unsafe_allow_html=True)