"""Modelos ORM del esquema de persistencia: tablas ``documents`` y ``chunks``.

El esquema real lo crea la migración ``alembic/versions/0001_initial_schema.py``.
Estas clases describen las mismas tablas para que las consultas del ORM y
``alembic check`` trabajen contra la misma definición.

Decisiones de diseño (ver README, sección "Persistencia"):

- Dos tablas, porque un presupuesto produce N chunks. ``ON DELETE CASCADE`` borra los chunks
  al borrar su documento.
- ``metadata`` es JSONB en ambas tablas para los campos variables; el índice GIN permite
  consultar por claves arbitrarias sin migrar el esquema.
- ``embedding`` es ``vector(1536)``, la dimensión de ``text-embedding-3-small``.
- ``embedding`` es nullable para dejar abierta la ingesta asíncrona de sesiones posteriores.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import BigInteger, DateTime, ForeignKey, Index, String, Text, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

#: Dimensión de los vectores; cambiarla obliga a re-embedear todo el corpus.
VECTOR_DIMENSIONS = 1536


class Base(DeclarativeBase):
    """Base declarativa compartida por los modelos del pipeline y por ``alembic/env.py``."""


class Document(Base):
    """Un presupuesto ingestado.

    :ivar id: Clave primaria autoincremental.
    :ivar source_path: Ruta de origen del presupuesto; la ingesta la usa para detectar duplicados.
    :ivar document_type: Tipo de documento, por ejemplo ``historical_budget``.
    :ivar ingested_at: Momento de la ingesta, asignado por la base de datos.
    :ivar metadata_: Metadatos variables en JSONB; la columna SQL se llama ``metadata``.
    """

    __tablename__ = "documents"
    __table_args__ = (Index("ix_documents_source_path", "source_path"),)

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    source_path: Mapped[str] = mapped_column(Text, nullable=False)
    document_type: Mapped[str] = mapped_column(String(50), nullable=False)
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    metadata_: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, server_default="{}", nullable=False
    )


class ChunkRow(Base):
    """Fragmento de un documento con su embedding.

    El nombre es ``ChunkRow`` para no chocar con el modelo Pydantic
    :class:`~app.embedding_pipeline.schemas.Chunk`.

    :ivar id: Clave primaria autoincremental; es el ``chunk_id`` de las respuestas de búsqueda.
    :ivar document_id: Documento al que pertenece; ``ON DELETE CASCADE``.
    :ivar chunk_type: Tipo de chunk, por ejemplo ``budget_component``.
    :ivar content: Texto del chunk.
    :ivar embedding: Vector de ``VECTOR_DIMENSIONS`` dimensiones, o ``None``.
    :ivar metadata_: Metadatos variables en JSONB; la columna SQL se llama ``metadata``.
    :ivar created_at: Momento de creación, asignado por la base de datos.
    """

    __tablename__ = "chunks"
    __table_args__ = (
        Index("ix_chunks_document_id", "document_id"),
        Index("ix_chunks_chunk_type", "chunk_type"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    document_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )
    chunk_type: Mapped[str] = mapped_column(String(50), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float] | None] = mapped_column(Vector(VECTOR_DIMENSIONS), nullable=True)
    metadata_: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, server_default="{}", nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


# Índice GIN sobre el JSONB. Se crea con el objeto columna y fuera de __table_args__,
# para no depender de cómo SQLAlchemy resuelve nombres de columna al construir la tabla.
# La tabla indexa sus columnas por el nombre SQL ("metadata"), no por el atributo ("metadata_").
Index("ix_chunks_metadata_gin", ChunkRow.__table__.c["metadata"], postgresql_using="gin")
