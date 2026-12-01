# Estimador CAG

Servicio de estimación de proyectos software a partir de transcripciones de reuniones y documentación complementaria. Expone una API FastAPI con dos modos de uso: peticiones aisladas (`/api/v1/estimate`) y **sesiones multi-turno** (`/sessions`), que es el modo descrito en este documento. Un cliente Streamlit consume la API.

## Cómo se levanta

```powershell
uv sync
copy .env.example .env          # rellenar ANTHROPIC_API_KEY y el resto de variables
uv run uvicorn app.main:app --reload
uv run streamlit run app/streamlit_app.py
```

La API queda en `http://127.0.0.1:8000` y su documentación interactiva en `/docs`. El cliente lee la URL de la API de `ESTIMATOR_API_BASE_URL`.

## Cómo se ejecutan los tests

```powershell
uv run pytest tests/test_sessions_unit.py tests/test_sessions_api.py -v
uv run pytest -v                 # suite completa
```

- `tests/test_sessions_unit.py`: ventana deslizante, `ProjectMetadata`, extractor heurístico, adjuntos y plantilla del system prompt. No necesita red ni proveedor.
- `tests/test_sessions_api.py`: tests de integración con `httpx.AsyncClient` sobre la aplicación en memoria. El LLM se sustituye por un doble que graba los mensajes recibidos. Cubren la sesión de dos peticiones, el PDF que cambia la estimación y las 8 vueltas con el límite de `MAX_TURNS`.
- Los datos de prueba son sintéticos y están en `tests/sample_data.py`. El PDF de prueba se genera en memoria con `make_text_pdf`.

## Endpoints de sesión

| Método | Ruta | Descripción |
|--------|------|-------------|
| `POST` | `/sessions` | Crea una sesión y devuelve `{"session_id": "<uuid4>"}` (código 201). |
| `GET` | `/sessions/{session_id}` | Devuelve `project_metadata`, número de turnos y tamaño de la ventana. |
| `POST` | `/sessions/{session_id}/estimate` | `multipart/form-data` con `transcript` (obligatorio) y `attachments` (opcional, varios archivos). Devuelve `{"text", "prompt_version": "session-v1"}`. |

Formatos de adjunto aceptados: `.txt`, `.md` y `.pdf`, con un máximo de 5 MiB por archivo. Cualquier otro tipo responde 422.

## Camino elegido para los adjuntos: B (extracción de texto local)

Los adjuntos se convierten a texto dentro del servicio y se concatenan a la transcripción con un separador explícito:

```text
<transcripción>

--- attachment: requisitos.pdf ---
<texto extraído del PDF>
```

Motivos de la elección:

1. **Independiente del proveedor.** La ruta A exige una Files API concreta (OpenAI, Anthropic…) y que LiteLLM la soporte para cada modelo. Con la ruta B el mismo mensaje funciona con cualquier modelo que pasa por `LLMWrapper`.
2. **Testeable sin red.** El texto extraído es determinista, así que el test del PDF puede comprobar que el contenido llega al prompt sin llamar a ningún servicio externo.
3. **Caché coherente.** El texto del adjunto forma parte del mensaje de usuario, y por tanto de la clave de caché SHA-256. Cambiar un documento invalida la respuesta cacheada.
4. **Coste conocido.** El adjunto cuenta en los tokens de entrada como cualquier otro texto, y el límite de 5 MiB acota el tamaño.

La contrapartida es que los PDF escaneados (sin capa de texto) no se leen, porque no hay OCR. Esto se trataría como una mejora posterior.

## Sesiones, historial y metadatos

Cada sesión tiene dos piezas separadas, definidas en `app/services/sessions.py`:

- **`ConversationHistory`**: ventana deslizante de pares usuario+asistente. Con `MAX_TURNS = 6` (configurable por variable de entorno) se conservan los últimos 6 turnos. Al superar el límite se descartan los pares más antiguos enteros, así que la lista nunca empieza por un mensaje del asistente. El system prompt no se guarda aquí: se regenera en cada petición.
- **`ProjectMetadata`**: modelo Pydantic con `project_name`, `assumed_team_size`, `mentioned_technologies` y `agreed_scope`. Se inyecta en el system prompt dentro de un bloque `<project_metadata>`. Si la sesión está vacía (primera llamada), el bloque no aparece.

El system prompt se renderiza desde `app/prompts/session/v1/system.j2`. El mensaje enviado al modelo tiene la forma `[system, *historial, usuario]`.

Las sesiones viven en un diccionario en memoria del proceso protegido por un `Lock`. Es suficiente para un único proceso local. Al reiniciar se pierden, y varios workers no comparten sesiones. Esta limitación es intencionada en esta fase.

## Cómo se extrae `project_metadata`

Tras cada respuesta, `app/services/metadata_extractor.py` actualiza los metadatos con **heurística** (expresiones regulares y lectura de secciones), sin una segunda llamada al LLM.

Motivos de la elección:

- **Coste y latencia.** Una llamada extra por turno duplica el coste de cada mensaje y añade latencia visible en el chat. La heurística no cuesta nada.
- **Determinismo.** Con datos fijos, el resultado siempre es el mismo, así que los tests pueden comprobar valores exactos.
- **Formato controlado.** El system prompt pide una estructura fija (`## <nombre>`, `### Recommended team` con una viñeta por rol, `### Project summary`). Esa estructura hace fiables las señales que busca el extractor.

Reglas de fusión:

- `project_name`: se fija en el primer turno que lo menciona (etiqueta `Proyecto:` o primer encabezado `##` que no sea genérico) y no cambia después.
- `mentioned_technologies`: unión de las tecnologías de la lista conocida que aparecen en la transcripción y en la respuesta, sin duplicados.
- `assumed_team_size`: se cuenta el número de viñetas de la sección de equipo; una viñeta que empieza por un número cuenta como esas personas.
- `agreed_scope`: primer párrafo de la sección de resumen, si existe.

El coste de este enfoque es que una formulación inesperada del modelo puede dejar un campo vacío. En ese caso el campo conserva su valor anterior. Si la calidad de la extracción no basta, el siguiente paso sería el extractor con LLM, con un prompt que devuelva JSON validado con Pydantic.

## Documentación de código

Las funciones públicas de los módulos nuevos y modificados llevan docstrings en formato reST (`:param:`, `:returns:`, `:raises:`), pensadas para Sphinx con `autodoc`.

## Limitaciones conocidas

- Las sesiones no sobreviven a un reinicio del proceso.
- Los PDF escaneados no se leen (no hay OCR).
- `uv.lock` debe regenerarse con `uv lock` porque se añadieron `pypdf`, `python-multipart` y el grupo `dev` con `pytest`.
- La configuración heredada (`REDIS_URL`, `PRIMARY_MODEL`, `FALLBACK_MODEL`, `OPENAI_API_KEY`, `LLM_TIMEOUT`, `LLM_RETRIES`, `CACHE_TTL`) sigue sin declararse en `app/config.py`, tal como indica `proyecto.md`. Las llamadas reales a `get_llm_wrapper` fallarán hasta resolverlo; los tests sustituyen esa dependencia.

## Pipeline de embeddings (Sesión 07)

El módulo `app/embedding_pipeline/` convierte presupuestos históricos en JSON en chunks estructurales (un componente = un chunk) y los vectoriza con `text-embedding-3-small` de OpenAI. Desde la Sesión 08 los presupuestos **se persisten** en PostgreSQL con pgvector; ver la sección «Persistencia y búsqueda semántica (Sesión 08)» al final.

### Requisitos

- `OPENAI_API_KEY` en `.env`. El `.env` actual no la tiene: añádela tú a mano.
- Dependencias nuevas: `openai` y `tiktoken`. Tras actualizar `pyproject.toml`, ejecuta `uv lock` y luego `uv sync` para regenerar `uv.lock`.

### Endpoints y script (Sesión 07 → Sesión 08)

En la Sesión 07 `POST /embeddings/ingest` devolvía chunks con vectores y `scripts/compare.py` comparaba pares de textos. Ambos han cambiado en la Sesión 08: el endpoint persiste y devuelve solo identificadores, y `compare.py` se ha sustituido por `scripts/query_examples.py`. Los detalles actuales están en la sección de la Sesión 08.

### Dataset de ejemplo

`data/budgets_sample.json` contiene 15 presupuestos **sintéticos e inventados**, con el esquema del enunciado de la sesión. No son datos reales del curso ni de la Sesión 06.

### Tests

Ningún test llama a OpenAI: usan dobles del cliente y un contador de tokens determinista.

```bash
uv run pytest tests/test_embedding_schemas.py tests/test_embedding_chunker.py tests/test_embedding_embedder.py tests/test_embedding_router.py tests/test_embedding_models.py tests/test_query_examples.py -v
```

Los docstrings están en formato reST (`:param:`, `:returns:`, `:raises:`) para que Sphinx los documente con autodoc.

## Persistencia y búsqueda semántica (Sesión 08)

PostgreSQL con pgvector persiste cada presupuesto como un `document` con sus `chunks` (cada uno con su embedding) en una sola transacción, y `POST /search` devuelve los *k* chunks más cercanos por distancia coseno.

### Puesta en marcha

En Windows, `arrancar.cmd`; en Linux y macOS, `./arrancar.sh`. Los dos llaman a `arrancar.py`, que hace todo el flujo de esta sección en orden: levanta Postgres, aplica las migraciones, ejecuta los tests, arranca la API en el puerto 8080 en otra ventana, ingiere el dataset y genera `output_examples.txt`. Los pasos manuales de abajo son equivalentes.

```bash
docker compose up -d postgres
docker compose exec postgres psql -U estimator -d estimator -c "SELECT version();"
uv run alembic upgrade head
uv run python scripts/dev.py --port 8080
```

El servicio IA no tiene contenedor en este repositorio: la API corre en el host, como indica `docker-compose.yml`. Por eso los comandos del enunciado `docker compose run --rm ai_service ...` se ejecutan aquí con `uv run`.

### Contratos

- `POST /embeddings/ingest` recibe `{source_path, document_type, content}`, donde `content` es el presupuesto completo. Responde `200` con `document_id`, `chunks_created`, `embedding_dimension` (1536) e `ingestion_time_ms`. Si ya existe ese `source_path`, responde `409` con `document_id`. Ante un fallo del embedder responde `500` genérico y no deja filas.
- `POST /search` recibe `{query, k}` (`k` entre 1 y 100, por defecto 5) y devuelve `chunk_id`, `document_id`, `chunk_type`, `content`, `distance` y `metadata` por resultado.

Ingesta de los 15 presupuestos del dataset (con la API levantada en el puerto 8080; si no, ajusta `API_BASE_URL`):

```bash
API_BASE_URL=http://127.0.0.1:8080 uv run python scripts/ingest_sample.py
```

Las cinco consultas de ejemplo se ejecutan con `API_BASE_URL=http://127.0.0.1:8080 uv run python scripts/query_examples.py`. Para guardar la salida: `... > output_examples.txt`.

### Decisiones de diseño

**(a) Dos tablas y no una.** Un presupuesto produce N chunks. Con una sola tabla, los metadatos del documento se duplicarían en cada fila y no habría integridad referencial. Con `documents` y `chunks` unidas por una clave foránea con `ON DELETE CASCADE`, borrar un presupuesto borra sus chunks en la misma operación.

**(b) `metadata` como JSONB y no como columnas.** Lo estable (tipo de documento, tipo de chunk, fechas) va en columnas tipadas. Lo variable, que el chunker puede enriquecer (tags, ámbito, tecnologías), va en JSONB. El índice GIN permite consultar por claves arbitrarias sin migrar el esquema cada vez que aparece una clave nueva.

**(c) `cosine_distance` y no L2 ni producto interno.** Los embeddings de OpenAI están normalizados, así que coseno y producto interno dan resultados equivalentes. Usamos coseno porque es la convención más común en RAG y porque el futuro índice HNSW debe construirse con la misma operator class (`vector_cosine_ops`). Si la consulta usa un operador y el índice otro, Postgres ignora el índice en silencio y hace un sequential scan sin avisar.

**(d) Sin índice vectorial todavía.** Es deliberado. El sequential scan es el baseline contra el que se medirá el impacto del índice en directo. Para unas decenas de documentos y cientos de chunks, la latencia es aceptable.

### Limitaciones conocidas

- `ix_documents_source_path` es un índice **no único**, como indica el enunciado. Dos peticiones simultáneas con el mismo `source_path` podrían pasar la comprobación de duplicados a la vez. Una restricción `UNIQUE` lo cerraría, pero cambiaría el esquema acordado.
- `output_examples.txt` no está generado en este repositorio: requiere la API, Postgres y la clave de OpenAI en `.env`. Hay que ejecutar el script y guardar su salida real, sin rellenarla a mano.

### Tests de la Sesión 08

```bash
uv run pytest tests/test_embedding_router.py tests/test_embedding_models.py tests/test_query_examples.py tests/test_ingest_sample.py -v
```

Los tests de `tests/test_embedding_models.py` no necesitan base de datos: comprueban el esquema, el operador `<=>` de la consulta y el SQL offline de Alembic.

Los de `tests/test_embedding_integration.py` ejecutan la ingesta, la búsqueda, el duplicado, el rollback y el borrado en cascada contra PostgreSQL real. Se saltan si no se define `TEST_DATABASE_URL`, y usan una base de datos dedicada (`estimator_test`), nunca la de trabajo:

```bash
docker compose exec postgres psql -U estimator -d estimator -c "CREATE DATABASE estimator_test;"
TEST_DATABASE_URL=postgresql+asyncpg://estimator:estimator@localhost:5432/estimator_test uv run pytest tests/test_embedding_integration.py -v
```
