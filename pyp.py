import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import linkage, dendrogram
import matplotlib.pyplot as plt

# =====================================
# KONFIGURASI
# =====================================
st.set_page_config(
    page_title="Abalone Analytics",
    page_icon="🌊",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background: radial-gradient(circle at top right,
    #102c70, #071631 45%, #050d20);
    color: white;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg,#071329,#0a1b3d);
}
[data-testid="stSidebar"] * {
    color: white !important;
}
h1,h2,h3 {color:#ffffff !important;}
.hero {
    background:linear-gradient(120deg,#103887,#0878f9,#126fbd);
    padding:30px;
    border-radius:20px;
    margin-bottom:25px;
    border:1px solid #348fff;
}
.hero h1 {color:white !important;}
.hero p {color:#d8eaff;}
.metric {
    background:linear-gradient(145deg,#102c60,#091b3b);
    border:1px solid #2589ff;
    border-radius:16px;
    padding:20px;
    min-height:110px;
}
.metric-label {color:#9bcaff;font-size:13px;}
.metric-value {color:white;font-size:27px;font-weight:800;}
.panel {
    background:#0b1d3d;
    border:1px solid #245caa;
    border-radius:16px;
    padding:18px;
}
</style>
""", unsafe_allow_html=True)

# =====================================
# MEMBACA DATA
# =====================================
@st.cache_data
def load_data():
    try:
        return pd.read_csv("abalone.csv")
    except FileNotFoundError:
        url = "https://raw.githubusercontent.com/google/yggdrasil-decision-forests/main/yggdrasil_decision_forests/test_data/dataset/abalone.csv"
        return pd.read_csv(url)

df = load_data()

# Penyesuaian nama kolom
df.columns = [str(c).strip() for c in df.columns]

if "Sex" in df.columns and "Type" not in df.columns:
    df = df.rename(columns={"Sex": "Type"})

if "Rings" not in df.columns:
    st.error("Kolom Rings tidak ditemukan dalam dataset.")
    st.stop()

numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
features = [c for c in numeric_cols if c != "Rings"]

if not features:
    st.error("Tidak ditemukan fitur numerik.")
    st.stop()

# =====================================
# SIDEBAR
# =====================================
with st.sidebar:
    st.markdown("# 🌊 ABALONE LAB")
    st.caption("DATA SCIENCE DASHBOARD")
    st.markdown("---")

    menu = st.radio(
        "NAVIGASI",
        [
            "🏠 Dashboard",
            "📊 Eksplorasi Data",
            "📈 Regresi",
            "🧩 Hierarchical Clustering",
            "📋 Data Abalone"
        ]
    )

    st.markdown("---")
    st.markdown("### 👩‍🎓 IDENTITAS")
    st.write("Nama: **Sesti**")
    st.write("NIM: **F1A224070**")
    st.write("NIM Genap")
    st.markdown("---")
    st.caption("Evaluasi Praktikum 10")

# =====================================
# HEADER
# =====================================
st.markdown("""
<div class="hero">
<small>DATA SCIENCE • PRAKTIKUM 10</small>
<h1>🌊 ABALONE ANALYTICS DASHBOARD</h1>
<p>Analisis Regresi dan Hierarchical Clustering</p>
</div>
""", unsafe_allow_html=True)

# =====================================
# KARTU STATISTIK
# =====================================
def card(label, value):
    st.markdown(f"""
    <div class="metric">
    <div class="metric-label">{label}</div>
    <div class="metric-value">{value}</div>
    </div>
    """, unsafe_allow_html=True)

# =====================================
# DASHBOARD
# =====================================
if menu == "🏠 Dashboard":

    st.subheader("Overview Dataset")

    c1,c2,c3,c4 = st.columns(4)

    with c1:
        card("TOTAL OBSERVASI",f"{len(df):,}")

    with c2:
        card("JUMLAH VARIABEL",str(df.shape[1]))

    with c3:
        card("FITUR NUMERIK",str(len(features)))

    with c4:
        card("RATA-RATA RINGS",f"{df['Rings'].mean():.2f}")

    st.markdown("---")

    kiri,kanan = st.columns([1.4,1])

    with kiri:
        st.markdown("### Distribusi Rings")
        fig = px.histogram(
            df,
            x="Rings",
            nbins=25,
            color_discrete_sequence=["#168cff"]
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig,use_container_width=True)

    with kanan:
        st.markdown("### Statistik Dataset")
        st.dataframe(
            df[numeric_cols].describe().round(2),
            use_container_width=True
        )

    st.markdown("### Cuplikan Data")
    st.dataframe(df.head(10),use_container_width=True)

# =====================================
# EKSPLORASI DATA
# =====================================
elif menu == "📊 Eksplorasi Data":

    st.subheader("Eksplorasi Data Abalone")

    pilihan = st.selectbox(
        "Pilih variabel",
        numeric_cols
    )

    fig = px.histogram(
        df,
        x=pilihan,
        marginal="box",
        color_discrete_sequence=["#168cff"]
    )

    fig.update_layout(template="plotly_dark")
    st.plotly_chart(fig,use_container_width=True)

    st.markdown("### Korelasi Antarvariabel")

    corr = df[numeric_cols].corr()

    fig = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="Blues"
    )

    fig.update_layout(template="plotly_dark")
    st.plotly_chart(fig,use_container_width=True)

    st.markdown("### Hubungan Variabel")

    x = st.selectbox("Variabel X",features,index=0)
    y = st.selectbox("Variabel Y",features,index=min(1,len(features)-1))

    fig = px.scatter(
        df,
        x=x,
        y=y,
        color="Rings",
        color_continuous_scale="Blues"
    )

    fig.update_layout(template="plotly_dark")
    st.plotly_chart(fig,use_container_width=True)

# =====================================
# REGRESI
# =====================================
elif menu == "📈 Regresi":

    st.subheader("Regresi Random Forest")

    st.write("Target prediksi: Rings")

    test_size = st.slider(
        "Data Testing (%)",
        10,40,20,5
    )

    # Gunakan fitur numerik
    X = df[features].copy()
    y = df["Rings"]

    valid = X.notna().all(axis=1) & y.notna()
    X = X.loc[valid]
    y = y.loc[valid]

    if st.button("🚀 Jalankan Regresi"):

        X_train,X_test,y_train,y_test = train_test_split(
            X,y,
            test_size=test_size/100,
            random_state=42
        )

        model = RandomForestRegressor(
            n_estimators=150,
            random_state=42
        )

        model.fit(X_train,y_train)

        pred = model.predict(X_test)

        mae = mean_absolute_error(y_test,pred)
        rmse = np.sqrt(mean_squared_error(y_test,pred))
        r2 = r2_score(y_test,pred)

        a,b,c = st.columns(3)

        with a:
            card("MAE",f"{mae:.3f}")

        with b:
            card("RMSE",f"{rmse:.3f}")

        with c:
            card("R² SCORE",f"{r2:.3f}")

        hasil = pd.DataFrame({
            "Aktual":y_test.values,
            "Prediksi":pred
        })

        st.markdown("### Aktual vs Prediksi")

        fig = px.scatter(
            hasil,
            x="Aktual",
            y="Prediksi",
            color_discrete_sequence=["#168cff"]
        )

        batas_min = min(hasil.min())
        batas_max = max(hasil.max())

        fig.add_trace(go.Scatter(
            x=[batas_min,batas_max],
            y=[batas_min,batas_max],
            mode="lines",
            name="Prediksi Ideal",
            line=dict(color="#20d6c4",dash="dash")
        ))

        fig.update_layout(template="plotly_dark")
        st.plotly_chart(fig,use_container_width=True)

        st.markdown("### Hasil Prediksi")
        st.dataframe(hasil,use_container_width=True)

        st.download_button(
            "⬇️ Download Hasil Regresi",
            hasil.to_csv(index=False).encode("utf-8"),
            "hasil_regresi.csv",
            "text/csv"
        )

        st.info(
            f"R² sebesar {r2:.3f}. "
            f"MAE sebesar {mae:.3f} dan RMSE sebesar {rmse:.3f}. "
            "MAE dan RMSE mengukur kesalahan prediksi."
        )

# =====================================
# HIERARCHICAL CLUSTERING
# =====================================
elif menu == "🧩 Hierarchical Clustering":

    st.subheader("Hierarchical Clustering")

    fitur_cluster = st.multiselect(
        "Pilih fitur clustering",
        features,
        default=features[:min(5,len(features))]
    )

    jumlah_cluster = st.slider(
        "Jumlah Cluster",
        2,8,3
    )

    max_sample = min(1000,len(df))

    jumlah_data = st.slider(
        "Jumlah Data",
        min_value=100 if max_sample >= 100 else 3,
        max_value=max_sample,
        value=min(500,max_sample),
        step=50 if max_sample >= 100 else 1
    )

    metode = st.selectbox(
        "Metode Linkage",
        ["ward","complete","average","single"]
    )

    if st.button("🔗 Jalankan Clustering"):

        if len(fitur_cluster)<2:
            st.warning("Pilih minimal dua fitur.")
        else:
            work = df[fitur_cluster].dropna()

            work = work.sample(
                n=min(jumlah_data,len(work)),
                random_state=42
            )

            scaler = StandardScaler()
            scaled = scaler.fit_transform(work)

            Z = linkage(
                scaled,
                method=metode
            )

            model = AgglomerativeClustering(
                n_clusters=jumlah_cluster,
                linkage=metode
            )

            labels = model.fit_predict(scaled)

            hasil = work.copy()
            hasil["Cluster"] = labels.astype(str)

            from sklearn.metrics import silhouette_score

            score = silhouette_score(scaled,labels)

            a,b = st.columns(2)

            with a:
                card("JUMLAH CLUSTER",str(jumlah_cluster))

            with b:
                card("SILHOUETTE SCORE",f"{score:.4f}")

            st.markdown("### Dendrogram")

            fig,ax = plt.subplots(figsize=(12,5))

            dendrogram(
                Z,
                truncate_mode="lastp",
                p=30,
                leaf_rotation=45,
                ax=ax
            )

            fig.patch.set_facecolor("#0a1935")
            ax.set_facecolor("#0a1935")
            ax.tick_params(colors="white")
            ax.set_title(
                "Dendrogram Hierarchical Clustering",
                color="white"
            )
            ax.set_xlabel("Kelompok Data",color="white")
            ax.set_ylabel("Jarak",color="white")

            st.pyplot(fig)
            plt.close(fig)

            st.markdown("### Visualisasi Cluster")

            fig = px.scatter(
                hasil,
                x=fitur_cluster[0],
                y=fitur_cluster[1],
                color="Cluster",
                color_discrete_sequence=px.colors.sequential.Blues
            )

            fig.update_layout(template="plotly_dark")
            st.plotly_chart(fig,use_container_width=True)

            st.markdown("### Rata-rata Cluster")

            st.dataframe(
                hasil.groupby("Cluster")[fitur_cluster].mean().round(3),
                use_container_width=True
            )

            st.markdown("### Hasil Pengelompokan")
            st.dataframe(hasil,use_container_width=True)

            st.download_button(
                "⬇️ Download Hasil Clustering",
                hasil.to_csv(index=False).encode("utf-8"),
                "hasil_clustering.csv",
                "text/csv"
            )

            st.info(
                f"Silhouette Score sebesar {score:.4f}. "
                "Nilai yang mendekati 1 menunjukkan pemisahan cluster "
                "yang semakin baik."
            )

# =====================================
# DATASET
# =====================================
elif menu == "📋 Data Abalone":

    st.subheader("Dataset Abalone")

    cari = st.text_input("Cari data")

    tampil = df.copy()

    if cari:
        mask = tampil.astype(str).apply(
            lambda col: col.str.contains(
                cari,
                case=False,
                na=False
            )
        ).any(axis=1)

        tampil = tampil[mask]

    st.write(f"Jumlah data: {len(tampil)}")

    st.dataframe(
        tampil,
        use_container_width=True,
        height=450
    )

    st.download_button(
        "⬇️ Download Dataset",
        df.to_csv(index=False).encode("utf-8"),
        "abalone.csv",
        "text/csv"
    )

# =====================================
# FOOTER
# =====================================
st.markdown("---")

st.markdown("""
<div style="text-align:center;color:#9bcaff;padding:15px;">
<b>🌊 ABALONE ANALYTICS DASHBOARD</b><br>
Evaluasi Praktikum 10<br>
Sesti | F1A224070 | 
</div>
""",unsafe_allow_html=True)
