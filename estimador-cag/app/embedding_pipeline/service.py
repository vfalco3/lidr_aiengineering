"""Casos de uso de persistencia y búsqueda del pipeline de embeddings.

Las funciones reciben la sesión, el chunker y el embedder como parámetros, así que los
tests pueden usar dobles sin tocar la base de datos real. Las consultas SQL viven aquí
y en :func:`build_search_statement`, que es una función pura y se puede inspeccionar
sin conexión.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence
from typing import Protocol

from sqlalchemy import Select, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.embedding_pipeline.embedder import EMBEDDING_DIMENSIONS
from app.embedding_pipeline.models import ChunkRow, Document
from app.embedding_pipeline.schemas import (
    Budget,
    Chunk,
    EmbeddedChunk,
    IngestDocumentResponse,
    SearchResult,
)


class DocumentAlreadyIngestedError(Exception):
    """Se lanza cuando ya existe un documento con el mismo ``source_path``.

    :ivar document_id: Identificador del documento existente.
    """

    def __init__(self, document_id: int) -> None:
        """Guardar el identificador del documento que ya existe.

        :param document_id: Clave primaria del documento existente.
        """
        super().__init__(f"document already ingested: {document_id}")
        self.document_id = document_id


class ChunkerLike(Protocol):
    """Contrato mínimo del chunker que usa la ingesta."""

    def chunk(self, budgets: list[Budget]) -> list[Chunk]:
        """Generar los chunks de una lista de presupuestos.

        :param budgets: Presupuestos validados.
        :returns: Chunks sin embedding.
        """
        ...


class EmbedderLike(Protocol):
    """Contrato mínimo del embedder que usan la ingesta y la búsqueda."""

    def embed_many(self, chunks: Sequence[Chunk]) -> list[EmbeddedChunk]:
        """Vectorizar varios chunks en una operación.

        :param chunks: Chunks a vectorizar.
        :returns: Chunks con su embedding, en el mismo orden.
        """
        ...

    def embed_one(self, text: str) -> list[float]:
        """Vectorizar un único texto.

        :param text: Texto a vectorizar.
        :returns: Vector del texto.
        """
        ...


async def find_document_id(session: AsyncSession, source_path: str) -> int | None:
    """Buscar el identificador de un documento por su ``source_path``.

    :param session: Sesión asíncrona activa.
    :param source_path: Ruta de origen a buscar.
    :returns: El ``id`` del documento, o ``None`` si no existe.
    """
    return await session.scalar(
        select(Document.id).where(Document.source_path == source_path).limit(1)
    )


async def ingest_document(
    session: AsyncSession,
    chunker: ChunkerLike,
    embedder: EmbedderLike,
    source_path: str,
    document_type: str,
    budget: Budget,
) -> IngestDocumentResponse:
    """Persistir un presupuesto como documento y sus chunks con embedding, en una sola transacción.

    Orden de operaciones dentro de la sesión:

    1. Comprobar que no existe un documento con el mismo ``source_path``.
    2. Insertar la fila en ``documents`` y hacer ``flush`` para obtener su ``id``.
    3. Chunkear el presupuesto.
    4. Vectorizar todos los chunks con una sola llamada al embedder, fuera del hilo del bucle.
    5. Insertar todas las filas de ``chunks`` y hacer ``commit``.

    Si el embedder falla en el paso 4, no se llega al ``commit`` y el documento no queda
    huérfano: al cerrar la sesión se revierte todo.

    :param session: Sesión asíncrona; esta función hace ``commit`` al final.
    :param chunker: Chunker estructural.
    :param embedder: Embedder con ``embed_many`` síncrono; se ejecuta en un hilo aparte.
    :param source_path: Ruta de origen, clave de deduplicación.
    :param document_type: Tipo de documento.
    :param budget: Presupuesto completo ya validado.
    :returns: Identificador del documento, número de chunks, dimensión y tiempo de la ingesta.
    :raises DocumentAlreadyIngestedError: Si ya existe un documento con ese ``source_path``.
    """
    started = time.perf_counter()

    existing_id = await find_document_id(session, source_path)
    if existing_id is not None:
        raise DocumentAlreadyIngestedError(existing_id)

    document = Document(source_path=source_path, document_type=document_type, metadata_={})
    session.add(document)
    await session.flush()

    chunks = chunker.chunk([budget])
    embedded = await asyncio.to_thread(embedder.embed_many, chunks)

    session.add_all(
        [
            ChunkRow(
                document_id=document.id,
                chunk_type=chunk.chunk_type,
                content=chunk.text,
                embedding=chunk.embedding,
                metadata_=chunk.metadata,
            )
            for chunk in embedded
        ]
    )
    await session.commit()

    elapsed_ms = int(round((time.perf_counter() - started) * 1000))
    return IngestDocumentResponse(
        document_id=document.id,
        chunks_created=len(embedded),
        embedding_dimension=EMBEDDING_DIMENSIONS,
        ingestion_time_ms=elapsed_ms,
    )


def build_search_statement(query_vector: Sequence[float], k: int) -> Select:
    """Construir la consulta de los ``k`` chunks más cercanos por distancia coseno.

    Usa ``cosine_distance`` (operador ``<=>``). Sin índice vectorial la base de datos hace
    un sequential scan, que es el punto de partida que se medirá en directo.

    :param query_vector: Vector de la consulta, con la misma dimensión que el corpus.
    :param k: Número de filas a devolver.
    :returns: Un ``Select`` con columnas ``chunk_id``, ``document_id``, ``chunk_type``,
        ``content``, ``chunk_metadata`` y ``distance``.
    """
    distance = ChunkRow.embedding.cosine_distance(list(query_vector))
    return (
        select(
            ChunkRow.id.label("chunk_id"),
            ChunkRow.document_id.label("document_id"),
            ChunkRow.chunk_type.label("chunk_type"),
            ChunkRow.content.label("content"),
            ChunkRow.metadata_.label("chunk_metadata"),
            distance.label("distance"),
        )
        .order_by(distance, ChunkRow.id)
        .limit(k)
    )


async def search_chunks(
    session: AsyncSession,
    embedder: EmbedderLike,
    query: str,
    k: int,
) -> list[SearchResult]:
    """Embeber la consulta con el mismo modelo que la ingesta y devolver los ``k`` chunks más cercanos.

    :param session: Sesión asíncrona de solo lectura.
    :param embedder: Embedder; ``embed_one`` se ejecuta en un hilo aparte.
    :param query: Texto de la consulta.
    :param k: Número de resultados.
    :returns: Resultados ordenados por distancia coseno ascendente.
    """
    query_vector = await asyncio.to_thread(embedder.embed_one, query)
    rows = (await session.execute(build_search_statement(query_vector, k))).all()
    return [
        SearchResult(
            chunk_id=row.chunk_id,
            document_id=row.document_id,
            chunk_type=row.chunk_type,
            content=row.content,
            distance=row.distance,
            metadata=row.chunk_metadata,
        )
        for row in rows
    ]
