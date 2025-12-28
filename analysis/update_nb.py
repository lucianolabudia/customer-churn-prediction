import json
import os

file_path = r"c:\Users\lucia\OneDrive\Escritorio\customer-churn-prediction\analysis\initial_analysis.ipynb"

# Nuevas celdas para agregar
new_cells = [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 10. Optimización de Hiperparámetros (Random Forest)\n",
    "Buscamos mejorar el Recall del modelo de Random Forest mediante una búsqueda aleatoria de hiperparámetros (RandomizedSearchCV)."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "from sklearn.model_selection import RandomizedSearchCV\n",
    "\n",
    "# 1. Configurar la grilla de parámetros\n",
    "param_dist = {\n",
    "    'n_estimators': [100, 200, 300],\n",
    "    'max_depth': [10, 20, 30, None],\n",
    "    'min_samples_split': [2, 5, 10],\n",
    "    'min_samples_leaf': [1, 2, 4]\n",
    "}\n",
    "\n",
    "# 2. Inicializar el modelo base\n",
    "rf_base = RandomForestClassifier(random_state=42)\n",
    "\n",
    "# 3. Configurar RandomizedSearchCV\n",
    "# n_iter=20 probará 20 combinaciones aleatorias de la grilla\n",
    "# scoring='recall' es la clave para mejorar la detección de la clase positiva (1)\n",
    "random_search = RandomizedSearchCV(\n",
    "    estimator=rf_base,\n",
    "    param_distributions=param_dist,\n",
    "    n_iter=20,\n",
    "    cv=3,\n",
    "    scoring='recall',\n",
    "    n_jobs=-1,\n",
    "    random_state=42,\n",
    "    verbose=1\n",
    ")\n",
    "\n",
    "# 4. Entrenar usando los datos balanceados (SMOTE)\n",
    "print(\"Iniciando búsqueda de hiperparámetros (esto puede tardar un poco)...\")\n",
    "# Nota: Usamos X_train_res y y_train_res que son las variables definidas en el paso de SMOTE anterior\n",
    "random_search.fit(X_train_res, y_train_res)\n",
    "\n",
    "# 5. Mostrar los mejores resultados\n",
    "print(\"\\n\" + \"=\"*40)\n",
    "print(\"   MEJORES PARÁMETROS ENCONTRADOS\")\n",
    "print(\"=\"*40)\n",
    "print(f\"Best Params: {random_search.best_params_}\")\n",
    "print(f\"Best Recall (CV): {random_search.best_score_:.4f}\")\n",
    "\n",
    "# 6. Evaluar el mejor modelo en el conjunto de test original\n",
    "best_rf_model = random_search.best_estimator_\n",
    "y_pred_optimized = best_rf_model.predict(X_test)\n",
    "\n",
    "print(\"\\n\" + \"=\"*40)\n",
    "print(\"   REPORT DE CLASIFICACIÓN (OPTIMIZADO)\")\n",
    "print(\"=\"*40)\n",
    "print(classification_report(y_test, y_pred_optimized))"
   ]
  }
]

# Leer, modificar y guardar
try:
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    data['cells'].extend(new_cells)
    
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
        
    print("Notebook actualizado correctamente con las celdas de optimización.")
except Exception as e:
    print(f"Error al actualizar el notebook: {e}")
