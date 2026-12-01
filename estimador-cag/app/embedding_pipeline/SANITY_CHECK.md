# Sanity check de embeddings: Sesión 07

> **Estado: pendiente de ejecución.** Los valores de similitud se obtienen llamando a la API de OpenAI (`text-embedding-3-small`) con la clave de tu `.env`. Esa ejecución no se ha hecho todavía, así que la tabla está vacía a propósito. Rellénala con la salida real y no con valores estimados. Nota de la Sesión 08: `scripts/compare.py` ha sido sustituido por `scripts/query_examples.py`; este registro corresponde a la Sesión 07.

Este sanity check no es una validación formal del modelo. Es un mínimo aceptable que demuestra que el pipeline funciona de extremo a extremo y que los embeddings separan razonablemente textos cercanos de textos lejanos.

## Cómo reproducirlo

Desde la raíz del proyecto, con `OPENAI_API_KEY` configurada en `.env`:

```bash
uv run python scripts/compare.py \
  --text-a "OAuth 2.0 authentication backend with JWT tokens for fintech mobile app" \
  --text-b "Authorization service using JSON Web Tokens for a banking application"

uv run python scripts/compare.py \
  --text-a "OAuth 2.0 authentication backend with JWT tokens for fintech mobile app" \
  --text-b "Database migration from MySQL to PostgreSQL with zero downtime"

uv run python scripts/compare.py \
  --text-a "Backend services" \
  --text-b "API development"
```

## Resultados

| Pareja | Texto 1 | Texto 2 | Expectativa | Similitud obtenida |
|--------|---------|---------|-------------|--------------------|
| A | OAuth 2.0 authentication backend with JWT tokens for fintech mobile app | Authorization service using JSON Web Tokens for a banking application | Alta (> 0.6) | _pendiente_ |
| B | OAuth 2.0 authentication backend with JWT tokens for fintech mobile app | Database migration from MySQL to PostgreSQL with zero downtime | Baja (< 0.4) | _pendiente_ |
| C | Backend services | API development | Sin expectativa fija | _pendiente_ |

## Comentario

_Pendiente. Cuando haya resultados, comenta en 3 a 5 líneas si encajan con la expectativa intuitiva, qué valor te sorprende y por qué. Si la pareja C sale alta o baja de forma inesperada, déjalo anotado: es material de discusión para la sesión en vivo._
