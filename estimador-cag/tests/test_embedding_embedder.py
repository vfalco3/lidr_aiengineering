"""Tests del embedder con un cliente falso de OpenAI.

Cubren el troceado en batches, el orden de salida, los reintentos ante
``RateLimitError`` y el cálculo del coste. No se llama a la API real.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from openai import RateLimitError

from app.embedding_pipeline.embedder import BATCH_SIZE, OpenAIEmbedder, estimate_cost_usd
from app.embedding_pipeline.schemas import Chunk


@dataclass
class FakeItem:
    """Elemento de respuesta con la forma que devuelve la API de embeddings.

    :ivar index: Posición del texto en el batch original.
    :ivar embedding: Vector devuelto para ese texto.
    """

    index: int
    embedding: list[float]


@dataclass
class FakeResponse:
    """Respuesta falsa con la forma ``response.data`` de la API.

    :ivar data: Lista de :class:`FakeItem`.
    """

    data: list[FakeItem]


class FakeEmbeddingsAPI:
    """Doble de ``client.embeddings`` que registra cada llamada.

    :param behaviour: Función opcional ``(número_de_llamada, entradas) -> respuesta``.
        Puede lanzar excepciones para simular fallos.
    """

    def __init__(self, behaviour: Callable[[int, list[str]], FakeResponse | None] | None = None) -> None:
        """Guardar el comportamiento simulado y preparar el registro de llamadas.

        :param behaviour: Comportamiento opcional de la API simulada.
        """
        self.calls: list[list[str]] = []
        self._behaviour = behaviour

    def create(self, *, model: str, input: list[str]) -> FakeResponse:
        """Simular ``embeddings.create``.

        Por defecto devuelve el vector ``[len(texto), 1.0]`` para cada entrada.

        :param model: Nombre del modelo; se ignora en el doble.
        :param input: Textos del batch.
        :returns: Respuesta falsa con los vectores.
        """
        self.calls.append(list(input))
        if self._behaviour is not None:
            response = self._behaviour(len(self.calls), list(input))
            if response is not None:
                return response
        return FakeResponse(
            data=[FakeItem(index=i, embedding=[float(len(text)), 1.0]) for i, text in enumerate(input)]
        )


class FakeClient:
    """Cliente falso con el atributo ``embeddings`` que usa :class:`OpenAIEmbedder`.

    :param behaviour: Comportamiento opcional pasado a :class:`FakeEmbeddingsAPI`.
    """

    def __init__(self, behaviour: Callable[[int, list[str]], FakeResponse | None] | None = None) -> None:
        """Crear el cliente falso con su API de embeddings simulada.

        :param behaviour: Comportamiento opcional de la API simulada.
        """
        self.embeddings = FakeEmbeddingsAPI(behaviour)


def make_chunks(count: int) -> list[Chunk]:
    """Crear chunks de prueba con texto y ``token_count`` conocidos.

    :param count: Número de chunks a generar.
    :returns: Lista de chunks con identificadores ``C000``, ``C001``, etc.
    """
    return [
        Chunk(
            chunk_id=f"BUD-2024-001::C{i:03d}",
            text=f"text {i}",
            metadata={"budget_id": "BUD-2024-001"},
            token_count=2,
        )
        for i in range(count)
    ]


def rate_limit_error() -> RateLimitError:
    """Construir una ``RateLimitError`` de la librería oficial de OpenAI.

    :returns: Excepción de límite de tasa lista para lanzar desde el doble.
    """
    request = httpx.Request("POST", "https://api.openai.com/v1/embeddings")
    return RateLimitError("rate limited", response=httpx.Response(429, request=request), body=None)


def make_embedder(behaviour: Callable[[int, list[str]], FakeResponse | None] | None = None) -> tuple[OpenAIEmbedder, FakeClient, list[float]]:
    """Crear un embedder con cliente falso y una función de espera que registra los segundos.

    :param behaviour: Comportamiento opcional de la API simulada.
    :returns: Tupla con el embedder, el cliente falso y la lista de esperas registradas.
    """
    sleeps: list[float] = []
    client = FakeClient(behaviour)
    embedder = OpenAIEmbedder(client=client, sleep=sleeps.append)
    return embedder, client, sleeps


def test_embed_one_returns_the_vector_of_a_single_text() -> None:
    """``embed_one`` envía un único texto y devuelve su vector."""
    embedder, client, _ = make_embedder()

    vector = embedder.embed_one("hola")

    assert vector == [4.0, 1.0]
    assert client.embeddings.calls == [["hola"]]


def test_embed_many_splits_inputs_into_batches_of_100() -> None:
    """250 chunks se envían en tres llamadas de 100, 100 y 50 textos."""
    embedder, client, _ = make_embedder()

    embedded = embedder.embed_many(make_chunks(250))

    assert BATCH_SIZE == 100
    assert [len(call) for call in client.embeddings.calls] == [100, 100, 50]
    assert len(embedded) == 250


def test_embed_many_returns_chunks_with_their_embeddings_in_input_order() -> None:
    """Cada chunk de salida conserva su metadata y su vector correspondiente."""
    embedder, _, _ = make_embedder()
    chunks = make_chunks(3)

    embedded = embedder.embed_many(chunks)

    assert [item.chunk_id for item in embedded] == [chunk.chunk_id for chunk in chunks]
    assert embedded[1].embedding == [float(len("text 1")), 1.0]
    assert embedded[1].metadata == {"budget_id": "BUD-2024-001"}


def test_embed_many_restores_order_when_api_returns_items_shuffled() -> None:
    """Si la API devuelve los vectores desordenados, se reordenan por ``index``."""

    def reversed_response(_call: int, texts: list[str]) -> FakeResponse:
        """Devolver los vectores en orden inverso al de las entradas.

        :param _call: Número de llamada; no se usa.
        :param texts: Textos del batch.
        :returns: Respuesta con los elementos invertidos.
        """
        items = [FakeItem(index=i, embedding=[float(len(t)), 1.0]) for i, t in enumerate(texts)]
        return FakeResponse(data=list(reversed(items)))

    embedder, _, _ = make_embedder(reversed_response)
    chunks = make_chunks(4)

    embedded = embedder.embed_many(chunks)

    assert [item.embedding[0] for item in embedded] == [float(len(c.text)) for c in chunks]


def test_embed_many_with_no_chunks_makes_no_api_call() -> None:
    """Una lista vacía no genera ninguna llamada a la API."""
    embedder, client, _ = make_embedder()

    assert embedder.embed_many([]) == []
    assert client.embeddings.calls == []


def test_rate_limit_is_retried_with_exponential_delays() -> None:
    """Tres ``RateLimitError`` seguidos se reintentan con esperas de 1, 2 y 4 segundos."""

    def fail_three_times(call: int, _texts: list[str]) -> FakeResponse | None:
        """Lanzar ``RateLimitError`` en las tres primeras llamadas y responder en la cuarta.

        :param call: Número de llamada, empezando en 1.
        :param _texts: Textos del batch; no se usan.
        :returns: ``None`` para usar la respuesta por defecto, o lanza la excepción.
        """
        if call <= 3:
            raise rate_limit_error()
        return None

    embedder, client, sleeps = make_embedder(fail_three_times)

    vector = embedder.embed_one("ok")

    assert vector == [2.0, 1.0]
    assert len(client.embeddings.calls) == 4
    assert sleeps == [1.0, 2.0, 4.0]


def test_rate_limit_gives_up_after_three_retries() -> None:
    """Si el límite persiste, se hacen 4 intentos en total y se propaga el error."""

    def always_limited(_call: int, _texts: list[str]) -> FakeResponse | None:
        """Lanzar siempre ``RateLimitError``.

        :param _call: Número de llamada; no se usa.
        :param _texts: Textos del batch; no se usan.
        :returns: Nunca devuelve; siempre lanza la excepción.
        """
        raise rate_limit_error()

    embedder, client, sleeps = make_embedder(always_limited)

    with pytest.raises(RateLimitError):
        embedder.embed_one("ok")

    assert len(client.embeddings.calls) == 4
    assert sleeps == [1.0, 2.0, 4.0]


def test_other_errors_propagate_without_retry() -> None:
    """Un error distinto de ``RateLimitError`` se propaga de inmediato, sin reintentos."""

    def boom(_call: int, _texts: list[str]) -> FakeResponse | None:
        """Lanzar un error genérico.

        :param _call: Número de llamada; no se usa.
        :param _texts: Textos del batch; no se usan.
        :returns: Nunca devuelve; siempre lanza la excepción.
        """
        raise ValueError("boom")

    embedder, client, sleeps = make_embedder(boom)

    with pytest.raises(ValueError, match="boom"):
        embedder.embed_one("ok")

    assert len(client.embeddings.calls) == 1
    assert sleeps == []


def test_estimate_cost_uses_price_per_million_tokens() -> None:
    """El coste se calcula con 0,02 USD por millón de tokens."""
    assert estimate_cost_usd(1_000_000) == pytest.approx(0.02)
    assert estimate_cost_usd(0) == 0.0
    assert estimate_cost_usd(500_000) == pytest.approx(0.01)
