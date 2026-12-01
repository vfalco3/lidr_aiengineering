"""Tests de integración del endpoint ``POST /embeddings/ingest``.

El chunker usa un contador de palabras y el embedder es un doble, así que los
tests no llaman a OpenAI ni necesitan la clave de API.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.embedding_pipeline.chunker import JSONStructuralChunker
from app.embedding_pipeline.embedder import PRICE_USD_PER_MILLION_TOKENS
from app.embedding_pipeline.router import get_chunker, get_embedder
from app.embedding_pipeline.schemas import Chunk, EmbeddedChunk
from app.main import app

SAMPLE_PATH = Path(__file__).resolve().parents[1] / "data" / "budgets_sample.json"


class FakeEmbedder:
    """Doble de ``OpenAIEmbedder`` que devuelve un vector fijo para cada chunk."""

    def embed_many(self, chunks: list[Chunk]) -> list[EmbeddedChunk]:
        """Adjuntar un vector fijo de tres dimensiones a cada chunk.

        :param chunks: Chunks a vectorizar.
        :returns: Chunks con embedding ``[0.1, 0.2, 0.3]``.
        """
        return [EmbeddedChunk(**chunk.model_dump(), embedding=[0.1, 0.2, 0.3]) for chunk in chunks]


class FailingEmbedder:
    """Doble que simula un fallo no controlado de la API de embeddings."""

    def embed_many(self, chunks: list[Chunk]) -> list[EmbeddedChunk]:
        """Lanzar un error con un detalle interno que no debe llegar al cliente.

        :param chunks: Chunks recibidos; no se usan.
        :returns: Nunca devuelve; siempre lanza ``RuntimeError``.
        """
        raise RuntimeError("secret upstream detail")


def fake_counter(text: str) -> int:
    """Contar palabras como aproximación determinista de tokens.

    :param text: Texto a contar.
    :returns: Número de palabras.
    """
    return len(text.split())


def load_sample_payload() -> dict[str, Any]:
    """Construir el cuerpo de la petición con el dataset de ejemplo.

    :returns: Diccionario ``{"budgets": [...]}`` listo para enviar.
    """
    return {"budgets": json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))}


@pytest.fixture
def client() -> Iterator[TestClient]:
    """Cliente de prueba con el chunker y el embedder sustituidos.

    :returns: Un ``TestClient`` sobre la aplicación real con dependencias falsas.
    """
    app.dependency_overrides[get_chunker] = lambda: JSONStructuralChunker(token_counter=fake_counter)
    app.dependency_overrides[get_embedder] = lambda: FakeEmbedder()
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_route_is_registered_under_embeddings_prefix() -> None:
    """La ruta completa es ``POST /embeddings/ingest`` y aparece en el esquema OpenAPI (Swagger)."""
    paths = app.openapi()["paths"]

    assert "/embeddings/ingest" in paths
    assert "post" in paths["/embeddings/ingest"]


def test_ingest_returns_embedded_chunks_and_stats(client: TestClient) -> None:
    """Con el dataset de ejemplo, la respuesta incluye un chunk por componente y estadísticas coherentes.

    :param client: Cliente de prueba con dependencias falsas.
    """
    payload = load_sample_payload()
    expected_chunks = sum(len(budget["components"]) for budget in payload["budgets"])

    response = client.post("/embeddings/ingest", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert len(body["chunks"]) == expected_chunks
    assert all(len(chunk["embedding"]) == 3 for chunk in body["chunks"])
    assert body["stats"]["total_budgets"] == 15
    assert body["stats"]["total_chunks"] == expected_chunks
    total_tokens = sum(chunk["token_count"] for chunk in body["chunks"])
    assert body["stats"]["total_tokens"] == total_tokens
    assert body["stats"]["estimated_cost_usd"] == pytest.approx(total_tokens / 1_000_000 * PRICE_USD_PER_MILLION_TOKENS)


def test_empty_budget_list_is_rejected_with_422(client: TestClient) -> None:
    """Una lista vacía de presupuestos falla la validación de FastAPI con 422.

    :param client: Cliente de prueba con dependencias falsas.
    """
    response = client.post("/embeddings/ingest", json={"budgets": []})

    assert response.status_code == 422


def test_invalid_sector_is_rejected_with_422(client: TestClient) -> None:
    """Un presupuesto con un sector fuera del universo cerrado falla con 422.

    :param client: Cliente de prueba con dependencias falsas.
    """
    payload = load_sample_payload()
    payload["budgets"][0]["client_metadata"]["sector"] = "education"

    response = client.post("/embeddings/ingest", json=payload)

    assert response.status_code == 422


def test_embedding_failure_returns_generic_500(client: TestClient) -> None:
    """Un fallo de la API devuelve 500 con mensaje genérico, sin filtrar el detalle interno.

    :param client: Cliente de prueba con dependencias falsas.
    """
    app.dependency_overrides[get_embedder] = lambda: FailingEmbedder()

    response = client.post("/embeddings/ingest", json=load_sample_payload())

    assert response.status_code == 500
    detail = response.json()["detail"]
    assert "No se han podido generar los embeddings" in detail
    assert "secret upstream detail" not in response.text
