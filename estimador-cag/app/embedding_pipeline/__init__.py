"""Pipeline de embeddings para presupuestos históricos.

Convierte presupuestos en JSON en chunks estructurales (un componente = un chunk),
los vectoriza con ``text-embedding-3-small`` de OpenAI y los persiste en PostgreSQL con
pgvector en las tablas ``documents`` y ``chunks``. La búsqueda semántica usa distancia coseno.

Módulos:

- :mod:`app.embedding_pipeline.schemas`: modelos Pydantic de entrada y salida.
- :mod:`app.embedding_pipeline.chunker`: chunker estructural para presupuestos.
- :mod:`app.embedding_pipeline.embedder`: cliente de OpenAI con batches y reintentos.
- :mod:`app.embedding_pipeline.models`: modelos ORM de ``documents`` y ``chunks``.
- :mod:`app.embedding_pipeline.db`: motor y sesiones asíncronas de SQLAlchemy.
- :mod:`app.embedding_pipeline.service`: ingesta transaccional y consulta de búsqueda.
- :mod:`app.embedding_pipeline.router`: endpoints ``POST /embeddings/ingest`` y ``POST /search``.
"""
