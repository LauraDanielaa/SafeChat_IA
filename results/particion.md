# Partición de datos

- Filas de `dataset.csv`: **2533**.
- Test externo: **500** filas (19.74% del total).
- Método: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`, fold 1 como test.
- El test queda reservado para el Paso 9.

## Dev

- Filas: **2033**.
- Grupos únicos: **102**.

### Distribución por clase

| Clase | Cantidad | Porcentaje |
|---|---:|---:|
| legitimo | 1239 | 60.94% |
| sospechoso | 342 | 16.82% |
| fraudulento | 452 | 22.23% |

### Distribución por origen

| Origen | Cantidad | Porcentaje |
|---|---:|---:|
| publico | 114 | 5.61% |
| sintetico | 1919 | 94.39% |

## Test

- Filas: **500**.
- Grupos únicos: **25**.

### Distribución por clase

| Clase | Cantidad | Porcentaje |
|---|---:|---:|
| legitimo | 319 | 63.80% |
| sospechoso | 81 | 16.20% |
| fraudulento | 100 | 20.00% |

### Distribución por origen

| Origen | Cantidad | Porcentaje |
|---|---:|---:|
| publico | 20 | 4.00% |
| sintetico | 480 | 96.00% |

## Verificación de grupos

- Grupos few-shot: **6**.

| Intersección | Resultado |
|---|---|
| Dev ∩ Test | VACÍA |
| Dev ∩ Few-shot | VACÍA |
| Test ∩ Few-shot | VACÍA |
