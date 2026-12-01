"""Tests de los endpoints ``POST /embeddings/ingest`` y ``POST /search``.

La sesión de base de datos es un doble en memoria, el chunker usa un contador de palabras
y el embedder es un doble. Así estos tests no necesitan PostgreSQL ni la clave de OpenAI.
La transacción real y el SQL se prueban en ``tests/test_embedding_integration.py``.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from fastapi import HTTPException

import app.embedding_pipeline.router as router_module
from app.embedding_pipeline.chunker import JSONStructuralChunker
from app.embedding_pipeline.embedder import OpenAIEmbedder
from app.embedding_pipeline.db import get_session
from app.embedding_pipeline.models import Document
from app.embedding_pipeline.router import get_chunker, get_embedder
from app.embedding_pipeline.schemas import Chunk, EmbeddedChunk
from app.main import app

SAMPLE_PATH = Path(__file__).resolve().parents[1] / "data" / "budgets_sample.json"
VECTOR_LEN = 1536


class FakeResult:
    """Doble de ``Result`` de SQLAlchemy con el método ``all``.

    :param rows: Filas que devuelve ``all``.
    """

    def __init__(self, rows: list[Any]) -> None:
        """Guardar las filas simuladas.

        :param rows: Filas que devolverá ``all()``.
        """
        self._rows = rows

    def all(self) -> list[Any]:
        """Devolver una copia de las filas simuladas.

        :returns: Lista de filas.
        """
        return list(self._rows)


class FakeSession:
    """Doble de ``AsyncSession`` que registra lo que la ruta intenta persistir.

    :ivar existing_document_id: Si no es ``None``, ``scalar`` lo devuelve como documento ya existente.
    :ivar search_rows: Filas que devuelve ``execute`` en las búsquedas.
    :ivar documents: Documentos añadidos a la sesión.
    :ivar chunks: Filas de chunks añadidas con ``add_all``.
    :ivar committed: ``True`` solo si la ruta llegó a ``commit``.
    """

    def __init__(self, existing_document_id: int | None = None, search_rows: list[Any] | None = None) -> None:
        """Preparar la sesión simulada sin datos previos.

        :param existing_document_id: Documento preexistente con ese ``source_path``, o ``None``.
        :param search_rows: Filas que devolverá una búsqueda.
        """
        self.existing_document_id = existing_document_id
        self.search_rows = search_rows or []
        self.documents: list[Document] = []
        self.chunks: list[Any] = []
        self.committed = False
        self.next_document_id = 42

    async def scalar(self, statement: Any) -> int | None:
        """Simular la búsqueda de duplicados por ``source_path``.

        :param statement: Sentencia SQL; no se analiza.
        :returns: ``existing_document_id``.
        """
        return self.existing_document_id

    def add(self, obj: Any) -> None:
        """Registrar un documento añadido a la sesión.

        :param obj: Objeto ORM; solo se guardan los ``Document``.
        """
        if isinstance(obj, Document):
            self.documents.append(obj)

    async def flush(self) -> None:
        """Asignar identificadores a los documentos pendientes, como haría PostgreSQL.

        :returns: Nada; modifica los documentos en sitio.
        """
        for document in self.documents:
            if document.id is None:
                document.id = self.next_document_id

    def add_all(self, objects: list[Any]) -> None:
        """Registrar las filas de chunks añadidas a la sesión.

        :param objects: Filas ``ChunkRow``.
        """
        self.chunks.extend(objects)

    async def commit(self) -> None:
        """Marcar la transacción como confirmada.

        :returns: Nada.
        """
        self.committed = True

    async def execute(self, statement: Any) -> FakeResult:
        """Devolver las filas de búsqueda preparadas.

        :param statement: Sentencia SQL; no se analiza.
        :returns: Un :class:`FakeResult` con ``search_rows``.
        """
        return FakeResult(self.search_rows)


class FakeEmbedder:
    """Doble de ``OpenAIEmbedder``: devuelve vectores de 1536 dimensiones con valor constante."""

    def embed_many(self, chunks: list[Chunk]) -> list[EmbeddedChunk]:
        """Adjuntar un vector de 1536 valores a cada chunk.

        :param chunks: Chunks a vectorizar.
        :returns: Chunks con embedding ``[0.1] * 1536``.
        """
        return [EmbeddedChunk(**chunk.model_dump(), embedding=[0.1] * VECTOR_LEN) for chunk in chunks]

    def embed_one(self, text: str) -> list[float]:
        """Devolver el vector de la consulta.

        :param text: Consulta; no se usa.
        :returns: ``[0.1] * 1536``.
        """
        return [0.1] * VECTOR_LEN


class FailingEmbedder:
    """Doble que simula un fallo no controlado de la API de embeddings."""

    def embed_many(self, chunks: list[Chunk]) -> list[EmbeddedChunk]:
        """Lanzar un error con un detalle interno que no debe llegar al cliente.

        :param chunks: Chunks recibidos; no se usan.
        :returns: Nunca devuelve.
        :raises RuntimeError: Siempre.
        """
        raise RuntimeError("secret upstream detail")

    def embed_one(self, text: str) -> list[float]:
        """Lanzar el mismo error que ``embed_many``.

        :param text: Consulta; no se usa.
        :returns: Nunca devuelve.
        :raises RuntimeError: Siempre.
        """
        raise RuntimeError("secret upstream detail")


def fake_counter(text: str) -> int:
    """Contar palabras como aproximación determinista de tokens.

    :param text: Texto a contar.
    :returns: Número de palabras.
    """
    return len(text.split())


def load_budgets() -> list[dict[str, Any]]:
    """Leer el dataset sintético de presupuestos sin validar.

    :returns: Lista de presupuestos como diccionarios.
    """
    return json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))


def ingest_payload(index: int = 0) -> dict[str, Any]:
    """Construir el cuerpo de ``POST /embeddings/ingest`` con un presupuesto del dataset.

    :param index: Posición del presupuesto dentro del dataset.
    :returns: Diccionario con ``source_path``, ``document_type`` y ``content``.
    """
    budget = copy.deepcopy(load_budgets()[index])
    return {
        "source_path": f"data/budgets/{budget['budget_id']}.json",
        "document_type": "historical_budget",
        "content": budget,
    }


SEARCH_ROW = SimpleNamespace(
    chunk_id=156,
    document_id=12,
    chunk_type="budget_component",
    content="Backend service implementation with JWT-based authentication...",
    distance=0.231,
    chunk_metadata={"scope": "backend", "technologies": ["python", "fastapi"]},
)


@pytest.fixture
def session() -> FakeSession:
    """Sesión simulada nueva para cada test.

    :returns: Un :class:`FakeSession` sin documentos previos.
    """
    return FakeSession()


@pytest.fixture
def client(session: FakeSession) -> Iterator[TestClient]:
    """Cliente de prueba con sesión, chunker y embedder sustituidos.

    :param session: Sesión simulada compartida con el test.
    :returns: Un ``TestClient`` sobre la aplicación real con dependencias falsas.
    """
    app.dependency_overrides[get_session] = lambda: session
    app.dependency_overrides[get_chunker] = lambda: JSONStructuralChunker(token_counter=fake_counter)
    app.dependency_overrides[get_embedder] = lambda: FakeEmbedder()
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_both_routes_are_registered_in_openapi() -> None:
    """``/embeddings/ingest`` y ``/search`` existen como POST en el esquema OpenAPI."""
    paths = app.openapi()["paths"]

    assert "post" in paths["/embeddings/ingest"]
    assert "post" in paths["/search"]


def test_ingest_persists_one_document_and_one_chunk_per_component(client: TestClient, session: FakeSession) -> None:
    """Un presupuesto nuevo crea un documento, un chunk por componente y hace commit una sola vez.

    :param client: Cliente de prueba.
    :param session: Sesión simulada que registra la persistencia.
    """
    payload = ingest_payload()
    components = len(payload["content"]["components"])

    response = client.post("/embeddings/ingest", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"document_id", "chunks_created", "embedding_dimension", "ingestion_time_ms"}
    assert body["document_id"] == 42
    assert body["chunks_created"] == components
    assert body["embedding_dimension"] == VECTOR_LEN
    assert body["ingestion_time_ms"] >= 0
    assert session.committed is True
    assert [document.source_path for document in session.documents] == [payload["source_path"]]
    assert len(session.chunks) == components
    assert all(chunk.document_id == 42 for chunk in session.chunks)
    assert all(chunk.chunk_type == "budget_component" for chunk in session.chunks)
    assert all(len(chunk.embedding) == VECTOR_LEN for chunk in session.chunks)


def test_duplicate_source_path_returns_409_and_writes_nothing(client: TestClient, session: FakeSession) -> None:
    """Un ``source_path`` ya ingerido responde 409 con el identificador existente y no escribe nada.

    :param client: Cliente de prueba.
    :param session: Sesión simulada con un documento preexistente.
    """
    session.existing_document_id = 7

    response = client.post("/embeddings/ingest", json=ingest_payload())

    assert response.status_code == 409
    assert response.json() == {"detail": "Document already ingested", "document_id": 7}
    assert session.committed is False
    assert session.documents == []
    assert session.chunks == []


@pytest.mark.parametrize(
    "mutate",
    [
        lambda payload: payload.pop("source_path"),
        lambda payload: payload.__setitem__("document_type", ""),
        lambda payload: payload["content"].__setitem__("components", []),
        lambda payload: payload["content"]["client_metadata"].__setitem__("sector", "education"),
    ],
    ids=["missing_source_path", "empty_document_type", "no_components", "invalid_sector"],
)
def test_invalid_ingest_payload_returns_422(client: TestClient, session: FakeSession, mutate: Any) -> None:
    """Un payload que no cumple el contrato falla la validación de FastAPI con 422 y no toca la sesión.

    :param client: Cliente de prueba.
    :param session: Sesión simulada que debe quedar intacta.
    :param mutate: Función que corrompe el payload válido.
    """
    payload = ingest_payload()
    mutate(payload)

    response = client.post("/embeddings/ingest", json=payload)

    assert response.status_code == 422
    assert session.documents == [] and session.committed is False


def test_embedder_failure_returns_generic_500_and_does_not_commit(client: TestClient, session: FakeSession) -> None:
    """Un fallo del embedder devuelve 500 genérico, sin filtrar el detalle, y no llega a commit.

    :param client: Cliente de prueba.
    :param session: Sesión simulada que debe quedar sin commit.
    """
    app.dependency_overrides[get_embedder] = lambda: FailingEmbedder()

    response = client.post("/embeddings/ingest", json=ingest_payload())

    assert response.status_code == 500
    assert "No se ha podido completar la ingesta" in response.json()["detail"]
    assert "secret upstream detail" not in response.text
    assert session.committed is False


def test_search_returns_results_with_the_contract_fields(client: TestClient, session: FakeSession) -> None:
    """La respuesta de búsqueda contiene la consulta, k, el tiempo y los campos de cada resultado.

    :param client: Cliente de prueba.
    :param session: Sesión simulada con una fila de resultado.
    """
    session.search_rows = [SEARCH_ROW]
    query = "REST API with OAuth authentication for fintech sector"

    response = client.post("/search", json={"query": query, "k": 5})

    assert response.status_code == 200
    body = response.json()
    assert body["query"] == query
    assert body["k"] == 5
    assert isinstance(body["search_time_ms"], int) and body["search_time_ms"] >= 0
    assert body["results"] == [
        {
            "chunk_id": 156,
            "document_id": 12,
            "chunk_type": "budget_component",
            "content": "Backend service implementation with JWT-based authentication...",
            "distance": 0.231,
            "metadata": {"scope": "backend", "technologies": ["python", "fastapi"]},
        }
    ]


def test_search_defaults_k_to_five(client: TestClient, session: FakeSession) -> None:
    """Si el cliente no envía ``k``, la búsqueda usa 5.

    :param client: Cliente de prueba.
    :param session: Sesión simulada sin resultados.
    """
    response = client.post("/search", json={"query": "cualquier cosa"})

    assert response.status_code == 200
    assert response.json()["k"] == 5
    assert response.json()["results"] == []


@pytest.mark.parametrize(
    "payload",
    [{"query": "", "k": 5}, {"query": "x", "k": 0}, {"query": "x", "k": 101}, {"k": 5}],
    ids=["empty_query", "k_zero", "k_above_limit", "missing_query"],
)
def test_invalid_search_payload_returns_422(client: TestClient, payload: dict[str, Any]) -> None:
    """Consultas vacías o con ``k`` fuera de rango fallan con 422.

    :param client: Cliente de prueba.
    :param payload: Cuerpo inválido.
    """
    assert client.post("/search", json=payload).status_code == 422


def test_search_embedder_failure_returns_generic_500(client: TestClient) -> None:
    """Un fallo al vectorizar la consulta devuelve 500 genérico sin detalle interno.

    :param client: Cliente de prueba.
    """
    app.dependency_overrides[get_embedder] = lambda: FailingEmbedder()

    response = client.post("/search", json={"query": "x", "k": 5})

    assert response.status_code == 500
    assert response.json()["detail"] == "No se ha podido completar la búsqueda."
    assert "secret upstream detail" not in response.text


def test_get_embedder_without_openai_key_returns_503_with_clear_message(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sin ``OPENAI_API_KEY`` el proveedor del embedder responde 503 y nombra la variable que falta.

    :param monkeypatch: Fixture para vaciar la clave de la configuración durante el test.
    """
    monkeypatch.setattr(router_module.settings, "OPENAI_API_KEY", None)

    with pytest.raises(HTTPException) as exc_info:
        router_module.get_embedder()

    assert exc_info.value.status_code == 503
    assert "OPENAI_API_KEY" in exc_info.value.detail


def test_get_embedder_with_openai_key_returns_an_embedder(monkeypatch: pytest.MonkeyPatch) -> None:
    """Con clave configurada, el proveedor devuelve un ``OpenAIEmbedder`` (sin llamar a la red al crearlo).

    :param monkeypatch: Fixture para fijar una clave de prueba durante el test.
    """
    monkeypatch.setattr(router_module.settings, "OPENAI_API_KEY", "sk-test-no-real")

    assert isinstance(router_module.get_embedder(), OpenAIEmbedder)
