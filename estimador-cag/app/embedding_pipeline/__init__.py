"""Pipeline de embeddings para presupuestos históricos.

Convierte presupuestos en JSON en chunks estructurales (un componente = un chunk)
y los vectoriza con ``text-embedding-3-small`` de OpenAI. Los vectores se generan
en memoria y se devuelven por HTTP; no se persisten en ninguna base de datos.

Módulos:

- :mod:`app.embedding_pipeline.schemas`: modelos Pydantic de entrada y salida.
- :mod:`app.embedding_pipeline.chunker`: chunker estructural para presupuestos.
- :mod:`app.embedding_pipeline.embedder`: cliente de OpenAI con batches y reintentos.
- :mod:`app.embedding_pipeline.router`: endpoint ``POST /embeddings/ingest``.
"""
