"""Router FastAPI del pipeline de embeddings.

Se monta en ``app/main.py`` con el prefijo ``/embeddings``, de modo que el endpoint
completo queda como ``POST /embeddings/ingest``.
"""

import structlog
from fastapi import APIRouter, Depends, HTTPException

from app.embedding_pipeline.chunker import JSONStructuralChunker
from app.embedding_pipeline.embedder import OpenAIEmbedder, estimate_cost_usd
from app.embedding_pipeline.schemas import IngestRequest, IngestResponse, IngestStats

router = APIRouter(tags=["embeddings"])
log = structlog.get_logger()


def get_chunker() -> JSONStructuralChunker:
    """Proveer el chunker estructural como dependencia de FastAPI.

    Es un punto de sustitución para los tests mediante ``app.dependency_overrides``.

    :returns: Una instancia de :class:`~app.embedding_pipeline.chunker.JSONStructuralChunker`.
    """
    return JSONStructuralChunker()


def get_embedder() -> OpenAIEmbedder:
    """Proveer el embedder de OpenAI como dependencia de FastAPI.

    Es un punto de sustitución para los tests mediante ``app.dependency_overrides``.

    :returns: Una instancia de :class:`~app.embedding_pipeline.embedder.OpenAIEmbedder`.
    """
    return OpenAIEmbedder()


@router.post("/ingest", response_model=IngestResponse)
def ingest_budgets(
    payload: IngestRequest,
    chunker: JSONStructuralChunker = Depends(get_chunker),
    embedder: OpenAIEmbedder = Depends(get_embedder),
) -> IngestResponse:
    """Chunkear presupuestos, vectorizar los chunks y devolver el resultado.

    La secuencia es ``chunker.chunk(budgets)``, luego ``embedder.embed_many(chunks)`` y
    por último el ensamblado de la respuesta. Los errores de validación los gestiona
    FastAPI con 422. Los fallos de la API de embeddings devuelven 500 con un mensaje
    genérico, y el detalle queda en los logs.

    :param payload: Cuerpo validado con la lista de presupuestos.
    :param chunker: Chunker inyectado por FastAPI.
    :param embedder: Embedder inyectado por FastAPI.
    :returns: Chunks vectorizados y estadísticas agregadas.
    :raises fastapi.HTTPException: 500 si la API de embeddings falla de forma no controlada.
    """
    chunks = chunker.chunk(payload.budgets)

    try:
        embedded = embedder.embed_many(chunks)
    except Exception as exc:
        # Cualquier fallo de la API o de la red se reporta como 500 genérico, sin filtrar el detalle.
        log.exception("embedding_ingest_failed", budgets=len(payload.budgets), error_type=type(exc).__name__)
        raise HTTPException(
            status_code=500,
            detail="No se han podido generar los embeddings. Inténtalo de nuevo más tarde.",
        ) from None

    total_tokens = sum(chunk.token_count for chunk in chunks)
    stats = IngestStats(
        total_budgets=len(payload.budgets),
        total_chunks=len(embedded),
        total_tokens=total_tokens,
        estimated_cost_usd=estimate_cost_usd(total_tokens),
    )
    log.info("embedding_ingest_completed", **stats.model_dump())
    return IngestResponse(chunks=embedded, stats=stats)
