import pandas as pd
import joblib
import streamlit as st

st.sidebar.title("Informasi")
st.sidebar.success("Almira Lintang C")

st.title(" 🍅 Regresi Penjualan Tomat")
st.write(
    "Aplikasi machine learning regression untuk menghitung total penjualan tomat "
    "berdasarkan fitur `Harga`, `Hari`, `Cuaca`, dan `Promo`"
)

model_forest = joblib.load("model_forest.joblib")

# ---------- INPUT ----------
harga = st.slider("Harga", 0, 20000, 7000)
hari = st.selectbox("Hari", ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"])
cuaca = st.selectbox("Cuaca", ["Cerah", "Berawan", "Mendung", "Hujan"])
promo = st.radio("Promo", ["Ya", "Tidak"], horizontal=True, index=1)

# ---------- PREDIKSI ----------
if st.button("Prediksi"):
    data_baru = pd.DataFrame(
        [[harga, hari, cuaca, promo]],
        columns=["Harga", "Hari", "Cuaca", "Promo"]
    )

    prediksi = model_forest.predict(data_baru)[0]

    st.success(f"Model memprediksi total penjualan {prediksi:.0f}")
    st.toast("Prediksi selesai 🍅")
    st.balloons()
