import json
import os

file_path = r"c:\Users\lucia\OneDrive\Escritorio\customer-churn-prediction\analysis\initial_analysis.ipynb"

new_cells = [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 11. Interpretación del Modelo Final (Regresión Logística)\n",
    "Dado que la Regresión Logística obtuvo el mejor Recall, analizamos sus coeficientes para entender qué factores influyen más en la predicción de fuga."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# 1. Extraer coeficientes y asociarlos a las columnas\n",
    "# Asegurarnos de tener el modelo entrenado disponible (model_lr)\n",
    "# Si se ejecutó el loop anterior, el último modelo podría ser RF, así que re-seleccionamos LR del diccionario o lo re-entrenamos si es necesario.\n",
    "# Asumimos que 'models[\"Logistic Regression\"]' está disponible o lo recuperamos.\n",
    "model_lr = models[\"Logistic Regression\"]\n",
    "\n",
    "coefficients = model_lr.coef_[0]\n",
    "\n",
    "# 2. Crear DataFrame de importancia\n",
    "feature_importance = pd.DataFrame({\n",
    "    'Feature': X.columns,\n",
    "    'Coefficient': coefficients\n",
    "})\n",
    "\n",
    "# 3. Calcular valor absoluto para ordenar por magnitud de impacto\n",
    "feature_importance['Abs_Coefficient'] = feature_importance['Coefficient'].abs()\n",
    "feature_importance = feature_importance.sort_values(by='Abs_Coefficient', ascending=False)\n",
    "\n",
    "# 4. Graficar Top 10\n",
    "plt.figure(figsize=(10, 6))\n",
    "sns.barplot(data=feature_importance.head(10), x='Coefficient', y='Feature', palette='viridis')\n",
    "plt.title('Top 10 Factores Influyentes en Churn (Regresión Logística)')\n",
    "plt.xlabel('Coeficiente (Impacto)')\n",
    "plt.ylabel('Característica')\n",
    "plt.axvline(x=0, color='black', linestyle='--', linewidth=0.8)\n",
    "plt.show()\n",
    "\n",
    "# Mostrar la tabla también\n",
    "print(feature_importance.head(10)[['Feature', 'Coefficient']])"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 12. Guardado del Modelo y Escalador\n",
    "Guardamos el modelo entrenado y el objeto scaler para utilizarlos posteriormente en una aplicación productiva o API."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import joblib\n",
    "import os\n",
    "\n",
    "# Crear carpeta de modelos si no existe\n",
    "if not os.path.exists('../models'):\n",
    "    os.makedirs('../models')\n",
    "\n",
    "# Guardar modelo y scaler\n",
    "joblib.dump(model_lr, '../models/logistic_regression_model.pkl')\n",
    "joblib.dump(scaler, '../models/scaler.pkl')\n",
    "\n",
    "print(\"Modelo y scaler guardados exitosamente en la carpeta 'models/'\")"
   ]
  }
]

try:
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    data['cells'].extend(new_cells)
    
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
        
    print("Notebook actualizado con interpretación y guardado de modelo.")
except Exception as e:
    print(f"Error al actualizar el notebook: {e}")
