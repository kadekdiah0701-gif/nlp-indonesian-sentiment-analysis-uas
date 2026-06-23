import streamlit as st
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import re

# ==================================
# CONFIG PAGE
# ==================================
st.set_page_config(
    page_title="Analisis Sentimen Bahasa Indonesia",
    layout="wide"
)

# ==================================
# LOAD MODEL
# ==================================
model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

# ==================================
# PREPROCESSING
# ==================================
def clean_text(text):
    text = str(text)
    text = text.lower()
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    return text

# ==================================
# DATA VISUALISASI
# ==================================
sentiment_data = pd.DataFrame({
    "Sentimen": ["Positive", "Negative", "Neutral"],
    "Jumlah": [6416, 3432, 1152]
})

# ==================================
# CSS
# ==================================
st.markdown("""
<style>

.main {
    padding-top: 1rem;
}

.title {
    text-align: center;
    font-size: 38px;
    font-weight: bold;
}

.subtitle {
    text-align: center;
    color: gray;
    margin-bottom: 30px;
}

</style>
""", unsafe_allow_html=True)

# ==================================
# SIDEBAR
# ==================================
with st.sidebar:

    st.title("Dashboard Model")

    st.metric(
        label="Akurasi Model",
        value="87%"
    )

    st.metric(
        label="Jumlah Kelas",
        value="3"
    )

    st.divider()

    st.info("""
    Sistem klasifikasi sentimen
    Bahasa Indonesia menggunakan
    TF-IDF dan Logistic Regression.
    """)

    st.divider()

    st.subheader("Kategori Sentimen")

    st.success("Positive")
    st.info("Neutral")
    st.error("Negative")

# ==================================
# HEADER
# ==================================
st.markdown(
    '<div class="title">Analisis Sentimen Bahasa Indonesia</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Implementasi Natural Language Processing menggunakan TF-IDF dan Logistic Regression</div>',
    unsafe_allow_html=True
)

st.divider()

# ==================================
# INPUT USER
# ==================================
st.subheader("Analisis Sentimen")

user_input = st.text_area(
    "Masukkan Kalimat",
    placeholder="Contoh: Pelayanan restoran ini sangat cepat dan memuaskan"
)

# ==================================
# CONTOH INPUT
# ==================================
with st.expander("Contoh Kalimat"):

    st.write("Positive")
    st.code(
        "Pelayanan restoran ini sangat cepat dan memuaskan"
    )

    st.write("Neutral")
    st.code(
        "Pertandingan akan dilaksanakan besok malam"
    )

    st.write("Negative")
    st.code(
        "Saya kecewa dengan kualitas produk ini"
    )

# ==================================
# PREDIKSI
# ==================================
if st.button("Analisis Sentimen"):

    if user_input.strip() == "":
        st.warning("Masukkan teks terlebih dahulu.")

    else:

        clean = clean_text(user_input)

        vector = vectorizer.transform([clean])

        prediction = model.predict(vector)[0]

        probabilities = model.predict_proba(vector)[0]

        st.divider()

        st.subheader("Hasil Analisis")

        if prediction.lower() == "positive":
            st.success("Kategori: POSITIVE")

        elif prediction.lower() == "negative":
            st.error("Kategori: NEGATIVE")

        else:
            st.info("Kategori: NEUTRAL")

        st.subheader("Tingkat Keyakinan Model")

        prob_df = pd.DataFrame({
            "Sentimen": model.classes_,
            "Probabilitas": probabilities * 100
        })

        st.bar_chart(
            prob_df.set_index("Sentimen")
        )

        st.dataframe(
            prob_df.style.format({
                "Probabilitas": "{:.2f}"
            })
        )
# ==================================
# FOOTER
# ==================================
st.divider()

st.caption(
    "Ujian Akhir Semester - Natural Language Processing | Analisis Sentimen Bahasa Indonesia"
)