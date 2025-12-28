# 📉 Predicción de Fuga de Clientes (Telco Customer Churn)

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Scikit-Learn](https://img.shields.io/badge/Library-Scikit--Learn-orange)
![Status](https://img.shields.io/badge/Status-Modeling%20Complete-green)

Este proyecto de Ciencia de Datos tiene como objetivo identificar a los clientes de una empresa de telecomunicaciones que tienen una alta probabilidad de abandonar el servicio (Churn). A través de un análisis exhaustivo y modelos de Machine Learning, buscamos patrones clave para ayudar al negocio a tomar acciones preventivas de retención.

## 📋 Tabla de Contenidos

- [Contexto del Negocio](#-contexto-del-negocio)
- [Dataset](#-dataset)
- [Tecnologías Utilizadas](#-tecnologías-utilizadas)
- [Metodología y Flujo de Trabajo](#-metodología-y-flujo-de-trabajo)
- [Hallazgos Clave (Insights)](#-hallazgos-clave-insights)
- [Resultados del Modelado](#-resultados-del-modelado)
- [Estructura del Proyecto](#-estructura-del-proyecto)
- [Próximos Pasos](#-próximos-pasos)

---

## 💼 Contexto del Negocio

La pérdida de clientes (Churn) es uno de los problemas más costosos para las empresas de telecomunicaciones. El costo de adquirir un cliente nuevo es significativamente mayor que retener a uno existente.

**Objetivo:** Desarrollar un modelo predictivo que permita clasificar si un cliente se va a ir o no, priorizando la detección de fugas reales (alto Recall) para minimizar las pérdidas de ingresos.

## 💾 Dataset

El conjunto de datos utilizado es el famoso **Telco Customer Churn** disponible en Kaggle.

- **Filas:** ~7,000 clientes.
- **Variables:** 21 características (Datos demográficos, servicios contratados, información de cuenta).
- **Target:** `Churn` (Yes/No).

## 🛠 Tecnologías Utilizadas

- **Lenguaje:** Python
- **Manipulación de Datos:** Pandas, NumPy
- **Visualización:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Manejo de Desbalance:** Imbalanced-learn (SMOTE)
- **Serialización:** Joblib

## ⚙️ Metodología y Flujo de Trabajo

El proyecto siguió el ciclo de vida estándar de Data Science:

1.  **Limpieza de Datos (Data Wrangling):**
    - Conversión de `TotalCharges` a numérico y manejo de valores nulos.
    - Eliminación de variables irrelevantes (`customerID`).
    - Codificación de la variable objetivo (0/1).
2.  **Análisis Exploratorio (EDA):** Identificación de patrones en contratos, métodos de pago y antigüedad.
3.  **Ingeniería de Características:**
    - One-Hot Encoding para variables categóricas.
    - Escalado de datos (`StandardScaler`) para normalizar rangos numéricos.
4.  **Manejo de Desbalance:** Se aplicó **SMOTE (Synthetic Minority Over-sampling Technique)** en el set de entrenamiento para equilibrar las clases (Churn vs No Churn).
5.  **Modelado y Selección:**
    - Se compararon dos modelos: **Regresión Logística** vs **Random Forest**.
    - Optimización de hiperparámetros con `RandomizedSearchCV`.

## 💡 Hallazgos Clave (Insights)

A través del EDA y el análisis de coeficientes del modelo, descubrimos que:

- **Contratos Mensuales:** Son el factor de riesgo #1. Los clientes sin compromiso a largo plazo son los más propensos a irse.
- **Fibra Óptica:** Existe una alta tasa de fuga en usuarios de fibra óptica, lo que sugiere problemas de satisfacción o precio en este servicio específico.
- **Método de Pago:** El uso de "Electronic Check" está altamente correlacionado con la fuga.
- **Antigüedad (Tenure):** Es el mayor factor de protección. Si el cliente supera los primeros 6 meses, la probabilidad de fuga cae drásticamente.

## 📊 Resultados del Modelado

Dado que el objetivo es detectar clientes en riesgo, la métrica principal para la decisión fue el **Recall (Sensibilidad)** para la clase 1 (Churn).

| Modelo                     | Recall (Clase 1) | Observación                                                          |
| :------------------------- | :--------------: | :------------------------------------------------------------------- |
| **Regresión Logística**    |     **73%**      | **Modelo Seleccionado.** Mejor capacidad para detectar fugas reales. |
| Random Forest (Optimizado) |       66%        | Mayor precisión general, pero dejaba escapar más clientes en riesgo. |

Se seleccionó la **Regresión Logística** por su capacidad superior para identificar positivos verdaderos y su interpretabilidad para el negocio.

## 📂 Estructura del Proyecto

```bash
├── analysis/               # Notebooks de Jupyter con el paso a paso (EDA, Modelado)
├── data/                   # Dataset original (csv)
├── models/                 # Modelos entrenados (.pkl) y escaladores
├── app.py                  # Aplicación de Dashboard (Streamlit) - En desarrollo
├── requirements.txt        # Librerías necesarias
└── README.md               # Documentación del proyecto
```

## 🚀 Dashboard Interactivo

Para hacer este modelo accesible a usuarios no técnicos, se desarrolló una aplicación web con **Streamlit**.

![Dashboard Preview](assets/dashboard_preview.png)

**Características del Dashboard:**

- **Interfaz Intuitiva:** Barra lateral para ingresar parámetros del cliente (demográficos, servicios, pagos).
- **Procesamiento en Tiempo Real:** Transforma los inputs del usuario, aplica el escalado (`StandardScaler`) y consulta el modelo (`Logistic Regression`).
- **Visualización de Riesgo:** Gráfico de velocímetro (Gauge Chart) con Plotly para visualizar la probabilidad de fuga.
- **Sistema de Recomendación:** Si la probabilidad supera el 50%, el sistema sugiere acciones comerciales específicas (ej. ofrecer descuentos).

### 📍 Cómo ejecutar el Dashboard localmente

1.  Clona el repositorio.
2.  Instala las dependencias:
    ```bash
    pip install -r requirements.txt
    ```
3.  Ejecuta la aplicación:
    ```bash
    streamlit run app.py
    ```
