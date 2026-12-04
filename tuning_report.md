# Informe de optimización de hiperparámetros – Churn

## 1. Problema y objetivo de negocio
Predecir si un cliente de telecomunicaciones abandonará el servicio (`Churn`, clase positiva = `Yes` = 1). Dataset: `raw/data.json` (CSV pese a la extensión), 7 043 clientes, 20 columnas predictoras. Ni el repositorio ni un `BRIEFING.md`/`AGENTS.md` (no existen) definen costes de los errores, así que se asume lo habitual en retención y **no se inventan costes económicos**:
- **Falso negativo** (churner no detectado): se pierde un cliente sin intentar retenerlo → error más grave.
- **Falso positivo**: se ofrece una acción de retención a quien no se iba → coste menor.

## 2. Separación de datos y prevención de fugas
- Limpieza estructural previa: espacios en blanco → NaN, `TotalCharges` a numérico (11 blancos, todos clientes con `tenure=0`, se imputan dentro de la pipeline), `Churn` Yes/No → 1/0. No hay filas sin etiqueta.
- `customerID` se excluye (identificador; no aporta señal generalizable). El resto de columnas están disponibles al predecir; `TotalCharges` es histórico acumulado, no resultado.
- Un ID por fila → observaciones independientes, sin grupos ni dimensión temporal: partición aleatoria **estratificada**, `random_state=42`. Hay 40 filas con características idénticas a otra (clientes distintos); se conservan.
- Train 5 634 (26,54 % churn) / Test 1 409 (26,54 % churn), 80/20.
- Todo lo aprendido (imputación, one-hot, modelo) está dentro de la `Pipeline` y se ajusta por fold. Validación: `StratifiedKFold(5, shuffle, seed 42)` sobre train.
- El test solo se toca en `evaluate_on_test()`, que persiste resultados y aborta a la 3.ª llamada: baseline y final.

## 3. Clasificador y preprocesamiento
`RandomForestClassifier`: maneja bien mezclas de variables categóricas one-hot y numéricas, no exige escalado (por eso no se escala), soporta `class_weight` para el desbalance y es robusto con pocos ajustes. Preprocesamiento (`ColumnTransformer`): numéricas (`tenure`, `MonthlyCharges`, `TotalCharges`) → imputación por mediana; categóricas → imputación por moda + `OneHotEncoder(handle_unknown="ignore")`.
Sin remuestreo: el desbalance se trata con `class_weight`.

## 4. Métrica
**F2 de la clase churn** (`make_scorer(fbeta_score, beta=2, pos_label=1, average="binary")`): pondera el recall el doble que la precisión, coherente con que un FN es peor que un FP. Se usa la misma métrica en ambas búsquedas y la regla de predicción es `predict` (umbral 0,5) en baseline y modelo final. Métricas de test reportadas: F2, recall, precisión, F1, ROC-AUC y matriz de confusión.

## 5. Búsqueda aleatoria (60 candidatos × 5 folds = 300 ajustes)
| Parámetro | Valores |
|---|---|
| n_estimators | 100, 200, 300, 500, 800 |
| max_depth | None, 4, 6, 8, 12, 16, 24 |
| min_samples_leaf | 1, 2, 3, 5, 8, 12, 20 |
| min_samples_split | 2, 5, 10, 20 |
| max_features | sqrt, log2, 0.2, 0.35, 0.5 |
| class_weight | None, balanced, balanced_subsample |
| criterion | gini, entropy |

`n_jobs=-1`, `random_state=42`, `refit=True`. Resultados: `results/random_cv_results.csv`, `results/random_config.json`. Mejor: F2 CV = 0,7207.

## 6. Cómo orientó la cuadrícula
Agrupando `cv_results_` por parámetro:
- `class_weight=None`: media F2 0,506 (máx. 0,547) frente a ~0,69 con pesos → se elimina `None`; se mantienen `balanced` y `balanced_subsample`.
- Profundidad: los mejores candidatos usan 4–6 y `None`/16/24 rinden peor → 4, 6, 8.
- `min_samples_leaf`: top-12 entre 2 y 20 sin tendencia → 3, 5, 12.
- `n_estimators` 300–800 competitivos (100–200 inestables) → 300, 800. `max_features`: sqrt y 0.5 acotan el top → `sqrt`, 0.5.
- `criterion` y `min_samples_split` sin efecto visible → fijados (gini, 2).

Cuadrícula: 2×3×3×2×2 = **72 candidatos × 5 folds = 360 ajustes**, mismo CV y métrica. Resultados: `results/grid_cv_results.csv`, `results/grid_config.json`.

## 7. Comparación de candidatos y estabilidad
Aleatoria (top 5):

| Rank | n_est | depth | leaf | max_feat | class_weight | Media F2 | Std folds | Fit (s) |
|---|---|---|---|---|---|---|---|---|
| 1 | 800 | 4 | 5 | 0.5 | balanced_subsample | 0.7207 | 0.0176 | 4.38 |
| 2 | 500 | 6 | 2 | log2 | balanced | 0.7203 | 0.0239 | 1.66 |
| 3 | 200 | 4 | 5 | 0.2 | balanced_subsample | 0.7202 | 0.0189 | 0.91 |
| 4 | 300 | 6 | 5 | 0.35 | balanced_subsample | 0.7199 | 0.0167 | 1.92 |
| 5 | 800 | 6 | 3 | log2 | balanced | 0.7197 | 0.0230 | 2.39 |

Cuadrícula (top 6 y candidato elegido):

| Rank | n_est | depth | leaf | max_feat | class_weight | Media F2 | Std folds | Fit (s) |
|---|---|---|---|---|---|---|---|---|
| 1 | 800 | 6 | 3 | sqrt | balanced | 0.7224 | 0.0177 | 1.87 |
| 2 | 800 | 6 | 5 | sqrt | balanced_subsample | 0.7222 | 0.0203 | 2.51 |
| 3 | 800 | 6 | 3 | sqrt | balanced_subsample | 0.7221 | 0.0190 | 2.57 |
| 4 | 800 | 4 | 3 | 0.5 | balanced | 0.7215 | 0.0164 | 3.38 |
| 5 | 800 | 4 | 5 | 0.5 | balanced | 0.7214 | 0.0166 | 3.32 |
| 6 | 800 | 4 | 5 | 0.5 | balanced_subsample | 0.7211 | 0.0169 | 4.15 |
| 60 ◀ elegido | 300 | 8 | 3 | sqrt | balanced_subsample | 0.7089 | 0.0157 | 1.10 |

**Regla de estabilidad (fijada antes de ver el test), aplicada con `refit` callable en `GridSearchCV`:** entre los candidatos con media ≥ (mejor media − std del mejor), elegir el de menor desviación entre folds. Umbral = 0,7224 − 0,0177 = 0,7047.

**Observación honesta:** la regla eligió el candidato de menor std (0,0157), pero con una media 0,0135 inferior a la mejor, a cambio de solo ~0,002 menos de std; la diferencia de medias es menor que la std entre folds, así que es indistinguible estadísticamente, pero tampoco hay una ganancia clara de estabilidad. Los candidatos 1–6 son prácticamente equivalentes (0,7211–0,7224). La regla es burda (selecciona por mínima std dentro de una banda amplia); no se modificó tras ver el test para no contaminar la decisión. `best_estimator_` fue ajustado por la propia búsqueda con todo el entrenamiento; no hay `fit` manual posterior.

## 8. Hiperparámetros finales
`n_estimators=300, max_depth=8, min_samples_leaf=3, max_features="sqrt", class_weight="balanced_subsample", criterion="gini", min_samples_split=2, random_state=42`.

## 9. Rendimiento en test (evaluado una sola vez por modelo)
| Modelo | F2 | Recall | Precisión | F1 | ROC-AUC | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|---|---|
| Baseline (defaults, 100 árboles) | 0.5008 | 0.4786 | 0.6151 | 0.5383 | 0.8176 | 923 | 112 | 195 | 179 |
| Final (optimizado) | 0.7111 | 0.7754 | 0.5341 | 0.6325 | 0.8427 | 782 | 253 | 84 | 290 |

Predicciones y métricas: `results/test_evaluations.json`, `results/test_predictions_{baseline,final}.csv`.

## 10. Conclusión y limitaciones
- El modelo final mejora el baseline en la métrica objetivo (F2 +0,21), recall (+0,30), F1 y ROC-AUC (+0,025). Detecta 111 churners más (290 vs 179) a costa de 141 falsos positivos más y menor precisión (0,53 vs 0,62). La mayor parte de la mejora proviene de `class_weight` (el baseline sin pesos tiene recall bajo con umbral 0,5), no de ajuste fino de profundidad o tamaño; ver la meseta en el CV.
- Dentro del conjunto de candidatos, las diferencias de CV son pequeñas (≈0,01–0,03) frente a una std de ~0,02 entre folds.
- El coste relativo FN:FP es un supuesto (F2); con costes reales convendría optimizar el umbral y la métrica.
- Un único split de test (1 409 filas, 374 churners) da estimaciones con incertidumbre de varios puntos; no se calcularon intervalos.
- No se exploró otro tipo de modelo (p. ej. boosting o regresión logística) ni ajuste del umbral.

## Reproducción
```bash
pip install -r requirements.txt
python3 tuning.py all     # ~3 min en 8 núcleos; reinicia el presupuesto de 2 evaluaciones de test
```
Nota: la cuadrícula se fijó tras inspeccionar `random_cv_results.csv` (sección 6); `all` reutiliza esa constante `GRID`.
