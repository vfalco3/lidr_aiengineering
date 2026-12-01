"""Routers FastAPI del pipeline de embeddings.

Se montan en ``app/main.py``:

- ``router`` con prefijo ``/embeddings``: ``POST /embeddings/ingest`` persiste un presupuesto.
- ``search_router`` sin prefijo: ``POST /search`` devuelve los chunks más cercanos.
"""

from __future__ import annotations

import time

import structlog
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.embedding_pipeline.chunker import JSONStructuralChunker
from app.embedding_pipeline.db import get_session
from app.embedding_pipeline.embedder import OpenAIEmbedder
from app.embedding_pipeline.schemas import (
    IngestConflictResponse,
    IngestDocumentRequest,
    IngestDocumentResponse,
    SearchRequest,
    SearchResponse,
)
from app.embedding_pipeline.service import DocumentAlreadyIngestedError, ingest_document, search_chunks

router = APIRouter(tags=["embeddings"])
search_router = APIRouter(tags=["search"])
log = structlog.get_logger()


def get_chunker() -> JSONStructuralChunker:
    """Proveer el chunker estructural como dependencia de FastAPI.

    Es un punto de sustitución para los tests mediante ``app.dependency_overrides``.

    :returns: Una instancia de :class:`~app.embedding_pipeline.chunker.JSONStructuralChunker`.
    """
    return JSONStructuralChunker()


def get_embedder() -> OpenAIEmbedder:
    """Proveer el embedder de OpenAI como dependencia de FastAPI.

    Si falta ``OPENAI_API_KEY`` responde 503 con un mensaje explícito, en lugar de un 500 genérico
    cuyo motivo solo aparecería en los logs. La clave de Anthropic no sirve para embeddings.

    Es un punto de sustitución para los tests mediante ``app.dependency_overrides``.

    :returns: Una instancia de :class:`~app.embedding_pipeline.embedder.OpenAIEmbedder`.
    :raises fastapi.HTTPException: 503 si ``OPENAI_API_KEY`` está vacía o no definida.
    """
    if not settings.OPENAI_API_KEY:
        raise HTTPException(
            status_code=503,
            detail="Falta OPENAI_API_KEY en .env. El pipeline de embeddings necesita una clave de OpenAI.",
        )
    return OpenAIEmbedder()


@router.post(
    "/ingest",
    response_model=IngestDocumentResponse,
    responses={409: {"model": IngestConflictResponse, "description": "Document already ingested"}},
)
async def ingest_budget(
    payload: IngestDocumentRequest,
    session: AsyncSession = Depends(get_session),
    chunker: JSONStructuralChunker = Depends(get_chunker),
    embedder: OpenAIEmbedder = Depends(get_embedder),
) -> IngestDocumentResponse | JSONResponse:
    """Persistir un presupuesto como documento y sus chunks con embedding.

    Devuelve solo identificadores y métricas, nunca los vectores. Si ya existe un documento
    con el mismo ``source_path`` responde 409 con el ``document_id`` existente.

    :param payload: Documento con ``source_path``, ``document_type`` y ``content``.
    :param session: Sesión asíncrona inyectada; se revierte si la ingesta falla.
    :param chunker: Chunker inyectado por FastAPI.
    :param embedder: Embedder inyectado por FastAPI.
    :returns: 200 con :class:`~app.embedding_pipeline.schemas.IngestDocumentResponse`,
        o 409 con ``detail`` y ``document_id``.
    :raises fastapi.HTTPException: 500 con mensaje genérico ante cualquier otro fallo.
    """
    try:
        return await ingest_document(
            session,
            chunker,
            embedder,
            payload.source_path,
            payload.document_type,
            payload.content,
        )
    except DocumentAlreadyIngestedError as exc:
        return JSONResponse(
            status_code=409,
            content={"detail": "Document already ingested", "document_id": exc.document_id},
        )
    except Exception as exc:
        # El detalle (API de embeddings o base de datos) queda en los logs, no en la respuesta.
        log.exception("embedding_ingest_failed", source_path=payload.source_path, error_type=type(exc).__name__)
        raise HTTPException(
            status_code=500,
            detail="No se ha podido completar la ingesta. Inténtalo de nuevo más tarde.",
        ) from None


@search_router.post("/search", response_model=SearchResponse)
async def search(
    payload: SearchRequest,
    session: AsyncSession = Depends(get_session),
    embedder: OpenAIEmbedder = Depends(get_embedder),
) -> SearchResponse:
    """Devolver los ``k`` chunks más cercanos a la consulta por distancia coseno.

    :param payload: Consulta y número de resultados.
    :param session: Sesión asíncrona inyectada.
    :param embedder: Embedder inyectado; vectoriza la consulta con el mismo modelo que la ingesta.
    :returns: Resultados con ``distance``, ``chunk_type``, ``content`` y ``metadata``.
    :raises fastapi.HTTPException: 500 con mensaje genérico si falla el embedder o la base de datos.
    """
    started = time.perf_counter()
    try:
        results = await search_chunks(session, embedder, payload.query, payload.k)
    except Exception as exc:
        log.exception("search_failed", error_type=type(exc).__name__)
        raise HTTPException(status_code=500, detail="No se ha podido completar la búsqueda.") from None

    elapsed_ms = int(round((time.perf_counter() - started) * 1000))
    return SearchResponse(query=payload.query, k=payload.k, search_time_ms=elapsed_ms, results=results)
