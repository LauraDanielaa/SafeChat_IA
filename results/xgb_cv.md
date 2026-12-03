# Validación cruzada del backend XGBoost

- Datos: `data/processed/dev.csv`.
- Validación: `StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)`.
- Métrica: macro-F1 promedio por fold; pesos de clase balanceados en cada fold de entrenamiento.
- Macro-F1 promedio CV: **0.731203**.
- Desviación estándar entre folds: **0.046623**.

## Mejor configuración

```json
{
  "n_estimators": 400,
  "learning_rate": 0.07258163661702541,
  "max_depth": 3,
  "subsample": 0.9812534917643715,
  "colsample_bytree": 0.785233074785034
}
```
