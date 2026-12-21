import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Configuración de la página
st.set_page_config(
    page_title="Predicción de Churn - Telco",
    page_icon="📊",
    layout="wide"
)

# Cargar los modelos y métricas entrenados
@st.cache_resource
def cargar_artefactos():
    return joblib.load("telco_churn_models.joblib")

artifacts = cargar_artefactos()
pipelines = artifacts["pipelines"]
metrics_df = artifacts["metrics"]

# Título principal
st.title("📊 Simulador de Fuga de Clientes (Telco Customer Churn)")
st.markdown(
    "Aplicación interactiva para el **ACA N° 1** que compara en tiempo real tres modelos "
    "(**Regresión Logística**, **Random Forest** y **Red Neuronal MLP**) para estimar "
    "la probabilidad de abandono de un cliente."
)

# Barra lateral con los datos del cliente
st.sidebar.header("🧾 Datos del Cliente")

gender = st.sidebar.selectbox("Género", ["Female", "Male"])
senior = st.sidebar.selectbox("¿Adulto mayor (Senior Citizen)?", [0, 1], format_func=lambda x: "Sí" if x == 1 else "No")
partner = st.sidebar.selectbox("¿Tiene pareja?", ["Yes", "No"])
dependents = st.sidebar.selectbox("¿Tiene dependientes?", ["Yes", "No"])

tenure = st.sidebar.slider("Antigüedad (meses)", min_value=0, max_value=72, value=12)
contract = st.sidebar.selectbox("Tipo de contrato", ["Month-to-month", "One year", "Two year"])
paperless = st.sidebar.selectbox("Facturación electrónica (Paperless)", ["Yes", "No"])
payment = st.sidebar.selectbox(
    "Método de pago",
    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
)

monthly_charges = st.sidebar.slider("Cargo mensual ($)", min_value=18.0, max_value=120.0, value=70.0, step=0.5)
total_charges = st.sidebar.number_input(
    "Cargo total acumulado ($)",
    min_value=0.0,
    max_value=10000.0,
    value=float(round(tenure * monthly_charges, 2))
)

st.sidebar.subheader("Servicios Contratados")
phone = st.sidebar.selectbox("Servicio telefónico", ["Yes", "No"])
multiple_lines = st.sidebar.selectbox("Múltiples líneas", ["No", "Yes", "No phone service"])
internet = st.sidebar.selectbox("Servicio de internet", ["DSL", "Fiber optic", "No"])
online_sec = st.sidebar.selectbox("Seguridad en línea", ["No", "Yes", "No internet service"])
online_backup = st.sidebar.selectbox("Respaldo en línea", ["No", "Yes", "No internet service"])
device_prot = st.sidebar.selectbox("Protección de dispositivo", ["No", "Yes", "No internet service"])
tech_support = st.sidebar.selectbox("Soporte técnico", ["No", "Yes", "No internet service"])
streaming_tv = st.sidebar.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
streaming_movies = st.sidebar.selectbox("Streaming Películas", ["No", "Yes", "No internet service"])

# Construir DataFrame de entrada
input_data = pd.DataFrame([{
    "gender": gender,
    "SeniorCitizen": senior,
    "Partner": partner,
    "Dependents": dependents,
    "tenure": tenure,
    "PhoneService": phone,
    "MultipleLines": multiple_lines,
    "InternetService": internet,
    "OnlineSecurity": online_sec,
    "OnlineBackup": online_backup,
    "DeviceProtection": device_prot,
    "TechSupport": tech_support,
    "StreamingTV": streaming_tv,
    "StreamingMovies": streaming_movies,
    "Contract": contract,
    "PaperlessBilling": paperless,
    "PaymentMethod": payment,
    "MonthlyCharges": monthly_charges,
    "TotalCharges": total_charges
}])

# Calcular las mismas variables de Feature Engineering del notebook
service_cols = [
    "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"
]
input_data["num_services"] = input_data[service_cols].apply(lambda r: (r == "Yes").sum(), axis=1)
input_data["avg_monthly_spend"] = np.where(
    input_data["tenure"] > 0,
    input_data["TotalCharges"] / input_data["tenure"],
    input_data["MonthlyCharges"]
)
input_data["tenure_group"] = pd.cut(
    input_data["tenure"],
    bins=[-1, 12, 24, 48, 72],
    labels=["0-12m", "13-24m", "25-48m", "49-72m"]
).astype(str)

# Pestañas principales
tab1, tab2 = st.tabs(["🔮 Simulación en Vivo", "📈 Comparativa de Modelos"])

with tab1:
    st.subheader("Predicción de Riesgo de Abandono (Churn)")
    st.write("Modifica los controles en el menú izquierdo y observa cómo cambia la predicción de cada modelo:")

    cols = st.columns(3)
    resumen_probs = {}

    for col, (nombre, pipe) in zip(cols, pipelines.items()):
        pred = pipe.predict(input_data)[0]
        prob = pipe.predict_proba(input_data)[0][1] * 100
        resumen_probs[nombre] = prob

        with col:
            st.markdown(f"### {nombre}")
            st.metric(
                label="Probabilidad de fuga",
                value=f"{prob:.1f}%",
                delta="Alto riesgo" if pred == 1 else "Bajo riesgo",
                delta_color="inverse" if pred == 1 else "normal"
            )
            st.progress(min(int(prob), 100))
            if pred == 1:
                st.error("Predicción: **Se va (Churn = Sí)**")
            else:
                st.success("Predicción: **Se queda (Churn = No)**")

    st.divider()
    st.subheader("Comparación visual de probabilidades")
    prob_df = pd.DataFrame(
        list(resumen_probs.items()),
        columns=["Modelo", "Probabilidad de Fuga (%)"]
    ).set_index("Modelo")
    st.bar_chart(prob_df)

with tab2:
    st.subheader("Desempeño en el conjunto de prueba (Test 20%)")
    st.dataframe(
        metrics_df.style.format({
            "Accuracy": "{:.4f}",
            "Precision": "{:.4f}",
            "Recall": "{:.4f}",
            "F1-Score": "{:.4f}",
            "ROC-AUC": "{:.4f}"
        }),
        use_container_width=True
    )
    st.info(
        "**Nota:** En problemas de retención de clientes, **ROC-AUC** y **Recall** "
        "son métricas clave porque indican qué tan bien identifica el modelo a los clientes "
        "que realmente están en riesgo de cancelar el servicio."
    )