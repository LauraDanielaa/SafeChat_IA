# Resumen del dataset consolidado

- Total de mensajes en `dataset.csv`: **2533**.
- Mensajes reservados en `fewshot_pool.csv`: **60**.
- Grupos representados en `dataset.csv`: **127**.

## Distribución por etiqueta_riesgo

| Clase | Cantidad | Porcentaje |
|---|---:|---:|
| legitimo | 1558 | 61.51% |
| sospechoso | 423 | 16.70% |
| fraudulento | 552 | 21.79% |

## Distribución por origen

| Origen | Cantidad | Porcentaje |
|---|---:|---:|
| sintetico | 2399 | 94.71% |
| publico | 134 | 5.29% |

## Frecuencia de técnicas

| Técnica | Mensajes positivos |
|---|---:|
| suplantacion | 252 |
| urgencia | 250 |
| emocional | 267 |
| info_sensible | 210 |
| dinero | 221 |
| cambio_canal | 220 |
| enlace | 193 |

## Distribución por tipo_fraude

| Tipo | Cantidad |
|---|---:|
| sin_tipo_fraude | 1634 |
| familiar_cambio_numero | 140 |
| banco_bloqueo | 120 |
| paquete_retenido | 120 |
| premio_sorteo | 120 |
| oferta_empleo | 100 |
| prestamo_falso | 100 |
| inversion | 100 |
| codigo_whatsapp | 99 |

## Eliminaciones por filtro, clase y origen

### Vacios o invalidos

| Clase | Origen | Eliminados |
|---|---|---:|
| — | — | 0 |

### Duplicados exactos

| Clase | Origen | Eliminados |
|---|---|---:|
| sospechoso | publico | 1 |

### Casi duplicados

| Clase | Origen | Eliminados |
|---|---|---:|
| sospechoso | publico | 2 |
| fraudulento | sintetico | 1 |
| fraudulento | publico | 3 |
