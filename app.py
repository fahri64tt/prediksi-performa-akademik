import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="Prediksi Performa Akademik", page_icon="🎓", layout="wide")

FEATURES = [
    "Hours_Studied", "Attendance", "Previous_Scores", "Sleep_Hours",
    "Tutoring_Sessions", "Physical_Activity", "Parental_Involvement",
    "Access_to_Resources", "Extracurricular_Activities",
    "Motivation_Level", "Internet_Access", "Teacher_Quality",
    "School_Type", "Peer_Influence"
]
TARGET = "Exam_Score"

st.title("🎓 Prediksi Performa Akademik Siswa")
st.caption("Aplikasi demonstrasi Machine Learning — Linear Regression")
st.info(
    "Privasi: aplikasi ini dirancang untuk dijalankan secara lokal di komputer Anda. "
    "Jangan masukkan data pribadi atau dokumen sensitif siswa. Gunakan dataset publik/sintetis."
)

with st.expander("Tentang proyek", expanded=False):
    st.markdown("""
    **Masalah:** memahami hubungan faktor pembelajaran dengan capaian nilai ujian.

    **Model:** Linear Regression (regresi), karena target `Exam_Score` berupa angka.

    **Evaluasi:** pembagian data 80% training dan 20% testing, dengan MAE, RMSE, dan R².

    Dataset contoh: [Student Performance Factors di Kaggle](https://www.kaggle.com/datasets/lainguyn123/student-performance-factors).
    """)

uploaded = st.file_uploader("Unggah CSV dataset publik (StudentPerformanceFactors.csv)", type=["csv"])

if uploaded is None:
    st.warning("Unggah file CSV dataset untuk mulai melatih model. File diproses oleh aplikasi lokal ini.")
    st.markdown("Kolom yang diperlukan: " + ", ".join(f"`{c}`" for c in FEATURES + [TARGET]))
    st.stop()

try:
    df = pd.read_csv(uploaded)
except Exception as e:
    st.error(f"CSV tidak dapat dibaca: {e}")
    st.stop()

st.subheader("1. Pemeriksaan dataset")
st.write(f"Ukuran dataset: **{df.shape[0]:,} baris × {df.shape[1]} kolom**")
missing_cols = [c for c in FEATURES + [TARGET] if c not in df.columns]
if missing_cols:
    st.error("Kolom berikut tidak ditemukan: " + ", ".join(missing_cols))
    st.stop()

df = df.drop_duplicates().copy()
df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
df = df.dropna(subset=[TARGET])
if len(df) < 20:
    st.error("Data valid terlalu sedikit. Minimal 20 baris diperlukan untuk demo.")
    st.stop()

st.dataframe(df.head(10), use_container_width=True)
with st.expander("Ringkasan data dan missing values"):
    st.write(df[FEATURES + [TARGET]].describe(include="all").T)
    st.write(df[FEATURES + [TARGET]].isna().sum().rename("Jumlah missing values"))

X = df[FEATURES]
y = df[TARGET]
num_cols = X.select_dtypes(include=["number"]).columns.tolist()
cat_cols = X.select_dtypes(exclude=["number"]).columns.tolist()

numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median"))])
categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])
preprocessor = ColumnTransformer([
    ("numeric", numeric_pipe, num_cols),
    ("categorical", categorical_pipe, cat_cols)
])
model = Pipeline([
    ("preprocessor", preprocessor),
    ("regression", LinearRegression())
])

st.subheader("2. Pelatihan dan evaluasi model")
test_size = st.slider("Persentase data testing", min_value=10, max_value=40, value=20, step=5)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size / 100, random_state=42
)
model.fit(X_train, y_train)
pred = model.predict(X_test)

mae = mean_absolute_error(y_test, pred)
rmse = np.sqrt(mean_squared_error(y_test, pred))
r2 = r2_score(y_test, pred)

c1, c2, c3 = st.columns(3)
c1.metric("MAE", f"{mae:.3f}", help="Rata-rata kesalahan absolut; lebih kecil lebih baik.")
c2.metric("RMSE", f"{rmse:.3f}", help="Menghukum kesalahan besar; lebih kecil lebih baik.")
c3.metric("R² Score", f"{r2:.3f}", help="Proporsi variasi target yang dijelaskan model; mendekati 1 lebih baik.")

st.write(f"Data training: **{len(X_train):,}** | Data testing: **{len(X_test):,}**")
comparison = pd.DataFrame({
    "Nilai aktual": y_test.to_numpy(),
    "Nilai prediksi": pred
}).reset_index(drop=True)
st.markdown("**Perbandingan nilai aktual dan prediksi (10 baris pertama)**")
st.dataframe(comparison.head(10), use_container_width=True)
st.download_button(
    "Unduh seluruh hasil prediksi testing (CSV)",
    data=comparison.to_csv(index=False).encode("utf-8"),
    file_name="hasil_prediksi_testing.csv",
    mime="text/csv"
)

st.subheader("3. Prediksi nilai dengan input baru")
st.caption("Masukkan nilai faktor pembelajaran di bawah. Pilihan kategori mengikuti nilai yang tersedia pada dataset.")
with st.form("prediction_form"):
    values = {}
    cols = st.columns(2)
    for i, feature in enumerate(FEATURES):
        with cols[i % 2]:
            if feature in num_cols:
                series = pd.to_numeric(df[feature], errors="coerce").dropna()
                default = float(series.median()) if len(series) else 0.0
                min_v = float(series.min()) if len(series) else 0.0
                max_v = float(series.max()) if len(series) else max(default + 1, 1)
                if min_v == max_v:
                    max_v = min_v + 1
                values[feature] = st.number_input(
                    feature, min_value=min_v, max_value=max_v,
                    value=min(max(default, min_v), max_v), key=f"input_{feature}"
                )
            else:
                choices = sorted(df[feature].dropna().astype(str).unique().tolist())
                if not choices:
                    choices = ["Tidak diketahui"]
                values[feature] = st.selectbox(feature, choices, key=f"select_{feature}")
    submitted = st.form_submit_button("Prediksi nilai ujian", type="primary")

if submitted:
    new_data = pd.DataFrame([values], columns=FEATURES)
    result = float(model.predict(new_data)[0])
    st.success(f"Perkiraan nilai ujian: **{result:.2f}**")
    st.caption("Hasil ini hanya estimasi dari model latihan, bukan penilaian resmi atau dasar keputusan terhadap siswa.")

st.divider()
st.caption("Proyek pendidikan untuk pembelajaran. Dataset publik/sintetis tetap perlu diperiksa lisensi, kualitas, dan keterbatasannya.")
