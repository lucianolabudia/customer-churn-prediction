import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE

# 1. Cargar datos (asumiendo que ya están en ../data/ desde pasos anteriores, pero por seguridad uso la ruta relativa correcta)
# En el notebook la ruta es "../data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
df = pd.read_csv(r'c:\Users\lucia\OneDrive\Escritorio\customer-churn-prediction\data\telco_customer_churn.csv')

# 2. Limpieza y Prep básica (reproduciendo pasos previos del notebook)
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.dropna(inplace=True)
df.drop(columns=['customerID'], inplace=True)
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

# 3. Encoding y Split
df_dummies = pd.get_dummies(df, drop_first=True)
X = df_dummies.drop('Churn', axis=1)
y = df_dummies['Churn']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 4. Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. SMOTE
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train_scaled, y_train)

# 6. OPTIMIZACIÓN (El código nuevo)
print("Iniciando optimización de Random Forest...")

param_dist = {
    'n_estimators': [100, 200, 300],
    'max_depth': [10, 20, 30, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

rf_base = RandomForestClassifier(random_state=42)

random_search = RandomizedSearchCV(
    estimator=rf_base,
    param_distributions=param_dist,
    n_iter=20,
    cv=3,
    scoring='recall',
    n_jobs=-1,
    random_state=42,
    verbose=1
)

random_search.fit(X_train_res, y_train_res)

print("\n" + "="*40)
print("   MEJORES PARÁMETROS ENCONTRADOS")
print("="*40)
print(f"Best Params: {random_search.best_params_}")
print(f"Best Recall (CV): {random_search.best_score_:.4f}")

best_rf_model = random_search.best_estimator_
y_pred_optimized = best_rf_model.predict(X_test_scaled)

print("\n" + "="*40)
print("   REPORT DE CLASIFICACIÓN (OPTIMIZADO)")
print("="*40)
print(classification_report(y_test, y_pred_optimized))
