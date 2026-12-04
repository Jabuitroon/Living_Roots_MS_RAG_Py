# Traducción Nasa Yuwe (HU-13)

## Métricas Prometheus

El servicio expone `GET /metrics` para que Prometheus recopile métricas de
proceso y del endpoint RAG `POST /search`. `livingroots_rag_duration_seconds`
mide la latencia total y `livingroots_rag_requests_total` cuenta respuestas
por código HTTP. La etiqueta `cache_hit` se mantiene en `false` porque este
servicio no tiene caché en el endpoint de búsqueda.

El endpoint `POST /translate` solo lee entradas `VALIDATED` de
`tbl_glossary_herb`, `tbl_glossary_term` y `tbl_glossary_treatment`. Las
importaciones del Excel se crean como `DRAFT`; el servicio no escribe en la
base de datos. El caché se actualiza automáticamente cada 60 segundos.
Configura `GLOSSARY_DATABASE_URL` con una credencial PostgreSQL de solo lectura
para las tablas del glosario y la cola de revisión; además, las conexiones de
traducción abren transacciones `read-only`. `DATABASE_URL` permanece reservado
para las operaciones actuales de retrieval/reindexado.

El rol dedicado necesita `USAGE` en el esquema y `SELECT` únicamente en estas
tablas:

```sql
GRANT USAGE ON SCHEMA public TO living_roots_translator;
GRANT SELECT ON tbl_glossary_herb, tbl_glossary_term,
  tbl_glossary_treatment, tbl_translation_review
TO living_roots_translator;
```

El motor conserva segmentos desconocidos en español, marca la regla de
conjunción registrada como T2 y elimina tokens de apariencia Nasa Yuwe que no
estén en el glosario validado. La salida siempre devuelve segmentos con
procedencia, nivel de confianza y cobertura.
La regla de conjunción requiere evidencia T1 de dos plantas diferentes; NestJS
puede desactivarla con `TRANSLATION_ALLOW_DERIVED=false`.

Para errores del glosario o de PostgreSQL, `/translate` responde
`503 {"code":"TRANSLATION_UNAVAILABLE"}`. La API de NestJS puede degradar
entonces a la respuesta original en español.