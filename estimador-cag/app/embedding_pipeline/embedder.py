"""Cliente de embeddings de OpenAI con batches, reintentos y estimación de coste.

El cliente se puede inyectar para que los tests usen un doble en lugar de la API real.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any

import structlog
from openai import OpenAI, RateLimitError

from app.config import settings
from app.embedding_pipeline.schemas import Chunk, EmbeddedChunk

#: Modelo de embeddings usado por el pipeline.
EMBEDDING_MODEL = "text-embedding-3-small"

#: Dimensión por defecto del modelo; no se fuerza una menor en este ejercicio.
EMBEDDING_DIMENSIONS = 1536

#: Precio de referencia en USD por millón de tokens de entrada.
#: Los precios de OpenAI cambian con el tiempo: revisa la página oficial antes de usar esta cifra.
PRICE_USD_PER_MILLION_TOKENS = 0.02

#: Número de chunks por llamada a ``embeddings.create``.
BATCH_SIZE = 100

#: Esperas entre reintentos ante ``RateLimitError``: 3 reintentos de 1, 2 y 4 segundos.
RETRY_DELAYS_SECONDS: tuple[float, ...] = (1.0, 2.0, 4.0)

log = structlog.get_logger()


def estimate_cost_usd(total_tokens: int) -> float:
    """Calcular el coste estimado de una ingesta a partir de sus tokens.

    :param total_tokens: Número total de tokens enviados a la API.
    :returns: Coste estimado en USD, con el precio de :data:`PRICE_USD_PER_MILLION_TOKENS`.
    """
    return total_tokens / 1_000_000 * PRICE_USD_PER_MILLION_TOKENS


class OpenAIEmbedder:
    """Genera embeddings con la API de OpenAI.

    :param client: Cliente con la interfaz ``embeddings.create``. Si es ``None`` se crea
        un ``OpenAI`` con ``OPENAI_API_KEY`` de la configuración.
    :param sleep: Función de espera usada entre reintentos; los tests la sustituyen.
    :param model: Nombre del modelo de embeddings.
    """

    def __init__(
        self,
        client: Any | None = None,
        sleep: Callable[[float], None] = time.sleep,
        model: str = EMBEDDING_MODEL,
    ) -> None:
        """Preparar el cliente, la función de espera y el modelo.

        :param client: Cliente opcional; si es ``None`` se crea uno con la clave configurada.
        :param sleep: Función de espera para los reintentos.
        :param model: Nombre del modelo de embeddings.
        """
        self._client = client if client is not None else OpenAI(api_key=settings.OPENAI_API_KEY)
        self._sleep = sleep
        self._model = model

    def embed_one(self, text: str) -> list[float]:
        """Vectorizar un único texto.

        :param text: Texto a convertir en vector.
        :returns: Vector de embedding del texto.
        """
        return self._request_embeddings([text])[0]

    def embed_many(self, chunks: Sequence[Chunk]) -> list[EmbeddedChunk]:
        """Vectorizar una lista de chunks en batches de :data:`BATCH_SIZE`.

        Cada batch registra con structlog su número de chunks, tokens totales y latencia.
        El orden de salida coincide con el de entrada.

        :param chunks: Chunks a vectorizar.
        :returns: Chunks con su embedding, en el mismo orden que la entrada.
        :raises openai.RateLimitError: Si sigue fallando tras los 3 reintentos.
        """
        embedded: list[EmbeddedChunk] = []
        for batch_index, start in enumerate(range(0, len(chunks), BATCH_SIZE)):
            batch = chunks[start : start + BATCH_SIZE]
            tokens = sum(chunk.token_count for chunk in batch)

            started = time.perf_counter()
            vectors = self._request_embeddings([chunk.text for chunk in batch])
            latency_ms = round((time.perf_counter() - started) * 1000, 1)

            log.info(
                "embedding_batch_processed",
                batch_index=batch_index,
                chunks=len(batch),
                tokens=tokens,
                latency_ms=latency_ms,
                model=self._model,
            )
            embedded.extend(
                EmbeddedChunk(**chunk.model_dump(), embedding=vector)
                for chunk, vector in zip(batch, vectors, strict=True)
            )
        return embedded

    def _request_embeddings(self, texts: list[str]) -> list[list[float]]:
        """Llamar a la API para un batch con reintentos exponenciales ante ``RateLimitError``.

        Cualquier otro error se propaga sin reintentar.

        :param texts: Textos del batch, en orden.
        :returns: Vectores en el mismo orden que ``texts``.
        :raises openai.RateLimitError: Si el límite persiste tras los 3 reintentos.
        """
        attempt = 0
        while True:
            try:
                response = self._client.embeddings.create(model=self._model, input=texts)
            except RateLimitError:
                if attempt >= len(RETRY_DELAYS_SECONDS):
                    raise
                delay = RETRY_DELAYS_SECONDS[attempt]
                attempt += 1
                log.warning("embedding_rate_limited", attempt=attempt, delay_seconds=delay)
                self._sleep(delay)
                continue

            # La API puede devolver los vectores desordenados; se reordenan por índice.
            ordered = sorted(response.data, key=lambda item: item.index)
            return [list(item.embedding) for item in ordered]
