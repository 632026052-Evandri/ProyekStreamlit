
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Konfigurasi Halaman
st.set_page_config(page_title="Regresi Machine Learning", page_icon="⚙️", layout="wide")

# Judul Utama
st.title("⚙️ REGRESI MACHINE LEARNING")
st.write("Aplikasi demo Machine Learning menggunakan dataset dari UCI Repository & Scikit-Learn")

# Kotak Info
st.info("💡 Silakan atur parameter di sidebar, lalu klik tombol **Train Model** untuk memulai.")

# Expander Komentar & Feedback
with st.expander("💬 Buka Bagian Komentar & Feedback Publik"):
    nama_user = st.text_input("Nama Anda:")
    komentar = st.text_area("Tulis komentar atau feedback mengenai model ini:")
    if st.button("Kirim Feedback"):
        if nama_user and komentar:
            st.success(f"Terima kasih **{nama_user}**, feedback Anda telah dicatat!")
        else:
            st.warning("Harap isi nama dan komentar terlebih dahulu.")

st.divider()

# Sidebar untuk Pengaturan Parameter
st.sidebar.header("🛠️ Pengaturan Parameter")

nama_dataset = st.sidebar.selectbox(
    "1. Pilih Dataset",
    ("Diabetes", "California Housing")
)

algoritma = st.sidebar.selectbox(
    "2. Pilih Algoritma Regresi",
    ("Linear Regression", "Ridge Regression", "Lasso Regression", "Random Forest Regressor")
)

test_size = st.sidebar.slider("3. Ukuran Data Testing (%)", min_value=10, max_value=50, value=20, step=5) / 100.0
random_state = st.sidebar.number_input("4. Random State", min_value=0, max_value=100, value=42)

# Parameter tambahan khusus algoritma tertentu
alpha = 1.0
n_estimators = 100
if algoritma in ["Ridge Regression", "Lasso Regression"]:
    alpha = st.sidebar.slider("Alpha (Regularisasi)", 0.01, 10.0, 1.0)
elif algoritma == "Random Forest Regressor":
    n_estimators = st.sidebar.slider("Jumlah Pohon (n_estimators)", 10, 200, 100, step=10)

train_btn = st.sidebar.button("🚀 Train Model", type="primary", use_container_width=True)

# Fungsi Load Dataset
@st.cache_data
def load_data(name):
    if name == "Diabetes":
        data = datasets.load_diabetes()
    else:
        data = datasets.fetch_california_housing()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['target'] = data.target
    return df, data.DESCR

df, deskripsi = load_data(nama_dataset)

# Preview Dataset
st.subheader(f"📊 Preview Dataset: {nama_dataset}")
st.dataframe(df.head(10), use_container_width=True)

col_info1, col_info2 = st.columns(2)
col_info1.write(f"**Jumlah Baris (Sampel):** {df.shape[0]}")
col_info2.write(f"**Jumlah Kolom (Fitur):** {df.shape[1] - 1}")

st.divider()

# Proses Training & Hasil Evaluasi
if train_btn:
    with st.spinner("Sedang melatih model Machine Learning..."):
        X = df.drop(columns=['target'])
        y = df['target']
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=int(random_state)
        )
        
        # Inisialisasi Model
        if algoritma == "Linear Regression":
            model = LinearRegression()
        elif algoritma == "Ridge Regression":
            model = Ridge(alpha=alpha)
        elif algoritma == "Lasso Regression":
            model = Lasso(alpha=alpha)
        else:
            model = RandomForestRegressor(n_estimators=n_estimators, random_state=int(random_state))
            
        # Latih Model & Prediksi
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        # Hitung Metrik Evaluasi
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        st.subheader(f"📈 Hasil Evaluasi Model: {algoritma}")
        
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("R² Score", f"{r2:.4f}")
        m2.metric("MSE", f"{mse:.4f}")
        m3.metric("RMSE", f"{rmse:.4f}")
        m4.metric("MAE", f"{mae:.4f}")
        
        # Grafik Aktual vs Prediksi
        st.subheader("📉 Grafik Nilai Aktual vs Prediksi")
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.scatter(y_test, y_pred, alpha=0.6, color="#1f77b4", edgecolors="k")
        ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
        ax.set_xlabel("Nilai Aktual")
        ax.set_ylabel("Nilai Prediksi")
        ax.set_title(f"Aktual vs Prediksi ({algoritma})")
        st.pyplot(fig)
        
        # Tabel Perbandingan Hasil Prediksi
        st.subheader("📋 Perbandingan Data Aktual vs Hasil Prediksi")
        hasil_df = pd.DataFrame({
            "Nilai Aktual": y_test.values[:15],
            "Hasil Prediksi": np.round(y_pred[:15], 4),
            "Selisih (Error)": np.round(np.abs(y_test.values[:15] - y_pred[:15]), 4)
        })
        st.dataframe(hasil_df, use_container_width=True)
else:
    st.caption("👈 Buka menu sidebar di pojok kiri atas (ikon `>`), atur parameter, lalu klik **Train Model** untuk melihat metrik evaluasi dan grafik regresi.")
