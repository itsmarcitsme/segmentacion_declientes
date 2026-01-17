import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

st.set_page_config(page_title="Segmentación de clientes — Clustering", layout="wide")

@st.cache_data
def simular_clientes(n=2500, seed=7):
    rng=np.random.default_rng(seed)
    edad=rng.integers(18,78,n)
    ingresos=rng.normal(33000,16000,n).clip(7000,200000)
    productos=rng.poisson(2.2,n).clip(0,10)
    uso_digital=rng.normal(0.55,0.25,n).clip(0,1)
    saldo_ahorro=rng.normal(12000,17000,n).clip(0,400000)
    tarjetas=rng.poisson(1.4,n).clip(0,6)
    return pd.DataFrame({
        "edad":edad,
        "ingresos":ingresos,
        "productos":productos,
        "uso_digital":uso_digital,
        "saldo_ahorro":saldo_ahorro,
        "tarjetas":tarjetas
    })

def ajustar_kmeans(df, k):
    X=StandardScaler().fit_transform(df.values)
    km=KMeans(n_clusters=k, n_init=20, random_state=42)
    etiquetas=km.fit_predict(X)
    sil=silhouette_score(X, etiquetas) if k >= 2 else float("nan")
    out=df.copy()
    out["cluster"]=etiquetas
    perfil=out.groupby("cluster").mean(numeric_only=True).round(2)
    return out, perfil, float(sil)

st.title("Segmentación de clientes — Clustering (Demo)")
st.caption("Portafolio: segmentación con KMeans sobre variables simuladas.")

izq, der = st.columns([1,2])

with izq:
    n = st.slider("Número de clientes", 500, 8000, 2500, step=500)
    k = st.slider("Número de clusters (k)", 3, 8, 5)
    df = simular_clientes(n=n)
    clusterizado, perfil, sil = ajustar_kmeans(df, k)
    st.metric("Silhouette score", f"{sil:.3f}")
    st.write("Perfil de clusters (medias):")
    st.dataframe(perfil)

with der:
    st.subheader("Distribución de ingresos por cluster")
    fig = plt.figure(figsize=(7,4))
    clusterizado.boxplot(column="ingresos", by="cluster")
    plt.title("Ingresos por cluster")
    plt.suptitle("")
    plt.tight_layout()
    st.pyplot(fig)

    st.subheader("Muestra de clientes")
    st.dataframe(clusterizado.sample(25, random_state=1), height=360)
