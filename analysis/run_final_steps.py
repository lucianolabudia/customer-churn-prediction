import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from imblearn.over_sampling import SMOTE
import joblib
import os

# 1. Cargar y Preprocesar Datos
try:
    df = pd.read_csv(r'c:\Users\lucia\OneDrive\Escritorio\customer-churn-prediction\data\telco_customer_churn.csv')
except FileNotFoundError:
    print("Error: No se encontró el archivo csv.")
    exit()

df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.dropna(inplace=True)
df.drop(columns=['customerID'], inplace=True)
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

df_dummies = pd.get_dummies(df, drop_first=True)
X = df_dummies.drop('Churn', axis=1)
y = df_dummies['Churn']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
# (No necesitamos X_test_scaled para extraer coeficientes, solo entrenar)

# SMOTE
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train_scaled, y_train)

# 2. Entrenar Modelo Final (Logistic Regression)
print("Entrenando Regresión Logística...")
model_lr = LogisticRegression(random_state=42, max_iter=1000)
model_lr.fit(X_train_res, y_train_res)

# 3. Interpretación de Coeficientes
coefficients = model_lr.coef_[0]
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': coefficients
})
feature_importance['Abs_Coefficient'] = feature_importance['Coefficient'].abs()
feature_importance = feature_importance.sort_values(by='Abs_Coefficient', ascending=False)

print("\n" + "="*40)
print("   TOP 10 FACTORES INFLUYENTES (LR)")
print("="*40)
print(feature_importance.head(10)[['Feature', 'Coefficient']])

# 4. Guardar Modelo y Escalador
if not os.path.exists('models'):
    os.makedirs('models')

joblib.dump(model_lr, 'models/logistic_regression_model.pkl')
joblib.dump(scaler, 'models/scaler.pkl')

print("\nModelo y scaler guardados en 'models/logistic_regression_model.pkl' y 'models/scaler.pkl'")
