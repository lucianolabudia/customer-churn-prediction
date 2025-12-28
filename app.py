import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go

# ==============================================================================
# 1. CONFIGURACIÓN DE LA PÁGINA
# ==============================================================================
st.set_page_config(
    page_title="Telco Churn Predictor",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==============================================================================
# 2. ESTILO CSS PERSONALIZADO
# ==============================================================================
st.markdown("""
<style>
    /* Fuente moderna */
    @import url('https://fonts.googleapis.com/css2?family=Roboto:wght@300;400;700&display=swap');
    
    html, body, [class*="css"]  {
        font-family: 'Roboto', sans-serif;
    }

    /* Botones Rojos y Grandes */
    div.stButton > button {
        width: 100%;
        background-color: #FF4B4B;
        color: white;
        height: 3em;
        border-radius: 10px;
        font-size: 20px;
        font-weight: bold;
        border: none;
    }
    div.stButton > button:hover {
        background-color: #FF0000;
        color: white;
        border: 2px solid white;
    }

    /* Ajuste de Headers */
    h1 {
        color: #0E1117;
        text-align: center;
    }
    h2 {
        color: #31333F;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# 3. CARGA DE MODELOS CON CACHE
# ==============================================================================
@st.cache_resource
def load_models():
    try:
        model = joblib.load('models/model_churn_lr.pkl')
        scaler = joblib.load('models/scaler_churn.pkl')
        return model, scaler
    except FileNotFoundError:
        st.error("Error: No se encontraron los archivos del modelo. Asegúrate de que 'models/model_churn_lr.pkl' y 'models/scaler_churn.pkl' existan.")
        return None, None

model, scaler = load_models()

# ==============================================================================
# 4. INTERFAZ DE USUARIO (SIDEBAR)
# ==============================================================================
# Centrar imagen y cambiar color a blanco con filtro CSS
col1, col2, col3 = st.sidebar.columns([1, 2, 1])
with col2:
    st.image("https://cdn-icons-png.flaticon.com/512/2920/2920323.png", width=120)

# Inyectar CSS especifico para la imagen del sidebar (invertir color a blanco)
st.sidebar.markdown(
    """
    <style>
        [data-testid=stSidebar] [data-testid=stImage] {
            filter: invert(1) brightness(2);
            text-align: center;
            display: block;
            margin-left: auto;
            margin-right: auto;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.sidebar.title("Configuración de Cliente")
st.sidebar.markdown("Ingresa los datos para predecir la probabilidad de fuga.")

# --- Sección 1: Datos Personales ---
with st.sidebar.expander("👤 Datos Personales", expanded=True):
    gender = st.selectbox("Género", ["Femenino", "Masculino"])
    senior_citizen = st.selectbox("¿Es Jubilado (Senior Citizen)?", ["No", "Sí"])
    partner = st.selectbox("¿Tiene Pareja?", ["No", "Sí"])
    dependents = st.selectbox("¿Tiene Dependientes?", ["No", "Sí"])
    tenure = st.slider("Antigüedad (Meses)", 0, 72, 12)

# --- Sección 2: Servicios ---
with st.sidebar.expander("📡 Servicios Contratados"):
    phone_service = st.selectbox("Servicio Telefónico", ["No", "Sí"])
    
    multiple_lines = "No phone service"
    if phone_service == "Sí":
        multiple_lines = st.selectbox("Múltiples Líneas", ["No", "Sí"])
        
    internet_service = st.selectbox("Tipo de Internet", ["DSL", "Fibra Óptica", "No"])
    
    # Servicios adicionales (solo si tiene internet)
    online_security = "No internet service"
    online_backup = "No internet service"
    device_protection = "No internet service"
    tech_support = "No internet service"
    streaming_tv = "No internet service"
    streaming_movies = "No internet service"

    if internet_service != "No":
        online_security = st.selectbox("Seguridad Online", ["No", "Sí"])
        online_backup = st.selectbox("Backup Online", ["No", "Sí"])
        device_protection = st.selectbox("Protección de Dispositivo", ["No", "Sí"])
        tech_support = st.selectbox("Soporte Técnico", ["No", "Sí"])
        streaming_tv = st.selectbox("Streaming TV", ["No", "Sí"])
        streaming_movies = st.selectbox("Streaming Películas", ["No", "Sí"])

# --- Sección 3: Pagos y Facturación ---
with st.sidebar.expander("💳 Pagos y Facturación"):
    contract = st.selectbox("Tipo de Contrato", ["Mensual", "Un Año", "Dos Años"])
    paperless = st.selectbox("Facturación Sin Papel", ["No", "Sí"])
    payment_method = st.selectbox("Método de Pago", [
        "Electronic check", 
        "Mailed check", 
        "Bank transfer (automatic)", 
        "Credit card (automatic)"
    ])
    monthly_charges = st.number_input("Cargos Mensuales ($)", min_value=0.0, value=50.0)
    total_charges = st.number_input("Cargos Totales ($)", min_value=0.0, value=monthly_charges * tenure)

# ==============================================================================
# 5. LÓGICA DE PREDICCIÓN
# ==============================================================================

# Columnas exactas que espera el modelo (Orden CRÍTICO)
expected_columns = [
    'SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges', 
    'gender_Male', 
    'Partner_Yes', 
    'Dependents_Yes', 
    'PhoneService_Yes', 
    'MultipleLines_No phone service', 'MultipleLines_Yes', 
    'InternetService_Fiber optic', 'InternetService_No', 
    'OnlineSecurity_No internet service', 'OnlineSecurity_Yes', 
    'OnlineBackup_No internet service', 'OnlineBackup_Yes', 
    'DeviceProtection_No internet service', 'DeviceProtection_Yes', 
    'TechSupport_No internet service', 'TechSupport_Yes', 
    'StreamingTV_No internet service', 'StreamingTV_Yes', 
    'StreamingMovies_No internet service', 'StreamingMovies_Yes', 
    'Contract_One year', 'Contract_Two year', 
    'PaperlessBilling_Yes', 
    'PaymentMethod_Credit card (automatic)', 'PaymentMethod_Electronic check', 'PaymentMethod_Mailed check'
]

def preprocess_input():
    # 1. Inicializar diccionario con ceros
    data = {col: 0 for col in expected_columns}
    
    # 2. Mapear inputs numéricos/binarios directos
    data['SeniorCitizen'] = 1 if senior_citizen == "Sí" else 0
    data['tenure'] = tenure
    data['MonthlyCharges'] = monthly_charges
    data['TotalCharges'] = total_charges
    
    # 3. Mapear One-Hot Encoding (Features categóricas)
    
    if gender == "Masculino":
        data['gender_Male'] = 1
        
    if partner == "Sí":
        data['Partner_Yes'] = 1
        
    if dependents == "Sí":
        data['Dependents_Yes'] = 1
        
    if phone_service == "Sí":
        data['PhoneService_Yes'] = 1
        
    # Multiple Lines
    if multiple_lines == "Sí":
        data['MultipleLines_Yes'] = 1
    elif multiple_lines == "No phone service":
        data['MultipleLines_No phone service'] = 1
        
    # Internet Service
    if internet_service == "Fibra Óptica":
        data['InternetService_Fiber optic'] = 1
    elif internet_service == "No":
        data['InternetService_No'] = 1
        
    # Online Security etc (Similar logic)
    # Nota: Si es "No", ambas OHE (No internet y Yes) se quedan en 0, lo que implica "No" implícitamente en el modelo drop_first=True original,
    # PERO aquí tenemos las columnas explicitas. El modelo se entrenó con drop_first=True. 
    # Revisando las columnas esperadas: 'OnlineSecurity_No internet service', 'OnlineSecurity_Yes'.
    # Si el usuario elige "No" (teniendo internet), ambas quedan en 0. Correcto.
    
    if online_security == "Sí":
        data['OnlineSecurity_Yes'] = 1
    elif online_security == "No internet service":
        data['OnlineSecurity_No internet service'] = 1
        
    if online_backup == "Sí":
        data['OnlineBackup_Yes'] = 1
    elif online_backup == "No internet service":
        data['OnlineBackup_No internet service'] = 1
        
    if device_protection == "Sí":
        data['DeviceProtection_Yes'] = 1
    elif device_protection == "No internet service":
        data['DeviceProtection_No internet service'] = 1
        
    if tech_support == "Sí":
        data['TechSupport_Yes'] = 1
    elif tech_support == "No internet service":
        data['TechSupport_No internet service'] = 1
        
    if streaming_tv == "Sí":
        data['StreamingTV_Yes'] = 1
    elif streaming_tv == "No internet service":
        data['StreamingTV_No internet service'] = 1
        
    if streaming_movies == "Sí":
        data['StreamingMovies_Yes'] = 1
    elif streaming_movies == "No internet service":
        data['StreamingMovies_No internet service'] = 1
        
    # Contract
    if contract == "Un Año":
        data['Contract_One year'] = 1
    elif contract == "Dos Años":
        data['Contract_Two year'] = 1
        
    if paperless == "Sí":
        data['PaperlessBilling_Yes'] = 1
        
    # Payment Method
    if payment_method == "Credit card (automatic)":
        data['PaymentMethod_Credit card (automatic)'] = 1
    elif payment_method == "Electronic check":
        data['PaymentMethod_Electronic check'] = 1
    elif payment_method == "Mailed check":
        data['PaymentMethod_Mailed check'] = 1
        
    # Crear DataFrame
    df = pd.DataFrame([data])
    return df

# ==============================================================================
# 6. MAIN APP LOGIC
# ==============================================================================

st.title("📉 Predicción de Fuga de Clientes (Churn)")
st.markdown("---")

if st.button("CALCULAR PROBABILIDAD DE FUGA"):
    if model is not None and scaler is not None:
        # Preprocesar
        input_df = preprocess_input()
        
        # Escalar
        input_scaled = scaler.transform(input_df)
        
        # Predecir
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0][1] # Probabilidad de Clase 1 (Churn)
        
        # Layout de Resultados
        col1, col2 = st.columns([1, 1])
        
        with col1:
            # Gráfico Gauge
            fig = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = probability * 100,
                title = {'text': "Probabilidad de Churn"},
                gauge = {
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "#FF4B4B" if probability > 0.5 else "#00CC96"},
                    'steps': [
                        {'range': [0, 50], 'color': "lightgray"},
                        {'range': [50, 100], 'color': "gray"}],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 50}
                }
            ))
            st.plotly_chart(fig, use_container_width=True)
            
        with col2:
            st.markdown("### Resultado del Análisis")
            if probability > 0.5:
                st.error(f"⚠️ **ALTO RIESGO**: Este cliente tiene una probabilidad del **{probability:.1%}** de abandonar la compañía.")
                st.markdown("""
                **Recomendación de Negocio:**
                - 📞 Contactar inmediatamente para ofrecer un descuento.
                - 🎁 Proponer un contrato a largo plazo (1 o 2 años) para reducir el riesgo.
                - 📉 Revisar si su facturación mensual es demasiado alta comparada con el mercado.
                """)
            else:
                st.success(f"✅ **BAJO RIESGO**: Este cliente parece satisfecho (Probabilidad: **{probability:.1%}**).")
                st.markdown("""
                **Recomendación de Negocio:**
                - 🤝 Mantener la relación actual.
                - 📧 Enviar encuestas de satisfacción periódicas.
                - ⭐ Ofrecer servicios adicionales (Cross-selling) como Streaming o Seguridad.
                """)
                
        # Mostrar datos técnicos (Opcional)
        with st.expander("Ver Datos Procesados (Debug)"):
            st.write(input_df)
    else:
        st.warning("El modelo no está cargado. Por favor verifica los archivos.")
