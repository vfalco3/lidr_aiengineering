"""Tests de integración contra PostgreSQL con pgvector real.

Se saltan si no está definida ``TEST_DATABASE_URL``. Usan una base de datos dedicada a los
tests: el fixture ejecuta ``alembic upgrade head`` al empezar y ``downgrade base`` al terminar,
así que nunca apuntes esta variable a la base de datos de trabajo.

Ejecución::

    docker compose up -d postgres
    docker compose exec postgres psql -U estimator -d estimator -c "CREATE DATABASE estimator_test;"
    TEST_DATABASE_URL=postgresql+asyncpg://estimator:estimator@localhost:5432/estimator_test \\
        uv run pytest tests/test_embedding_integration.py -v

Los vectores son sintéticos: el embedder de los tests asigna a cada chunk un eje del espacio,
así que la distancia coseno vale 0 o 1 y el orden esperado se puede calcular a mano.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path
from typing import Any, TypeVar

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.embedding_pipeline.chunker import JSONStructuralChunker
from app.embedding_pipeline.schemas import Budget, Chunk, EmbeddedChunk
from app.embedding_pipeline.service import DocumentAlreadyIngestedError, ingest_document, search_chunks

TEST_DATABASE_URL = os.environ.get("TEST_DATABASE_URL")

pytestmark = pytest.mark.skipif(
    not TEST_DATABASE_URL,
    reason="Define TEST_DATABASE_URL para ejecutar los tests de integración con PostgreSQL + pgvector",
)

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PATH = ROOT / "data" / "budgets_sample.json"
VECTOR_LEN = 1536
SOURCE_PATH = "data/budgets/BUD-2024-001.json"

T = TypeVar("T")


def axis_vector(axis: int) -> list[float]:
    """Vector de 1536 dimensiones con un 1.0 en ``axis`` y 0.0 en el resto.

    :param axis: Eje activo, entre 0 y 1535.
    :returns: Vector unitario sobre ese eje.
    """
    vector = [0.0] * VECTOR_LEN
    vector[axis] = 1.0
    return vector


class AxisEmbedder:
    """Embedder sintético: el chunk ``i`` cae en el eje ``i % 3`` y cualquier consulta en el eje 0.

    Con esto, la distancia coseno vale 0.0 para los chunks de los índices múltiplos de 3 y 1.0 para el resto.
    """

    def embed_many(self, chunks: list[Chunk]) -> list[EmbeddedChunk]:
        """Asignar a cada chunk su eje según su posición.

        :param chunks: Chunks en orden de ingesta.
        :returns: Chunks con embedding sintético.
        """
        return [
            EmbeddedChunk(**chunk.model_dump(), embedding=axis_vector(index % 3))
            for index, chunk in enumerate(chunks)
        ]

    def embed_one(self, text: str) -> list[float]:
        """Vectorizar cualquier consulta en el eje 0.

        :param text: Consulta; no se usa.
        :returns: Vector unitario del eje 0.
        """
        return axis_vector(0)


class FailingEmbedder:
    """Embedder que falla siempre, para comprobar que no quedan documentos huérfanos."""

    def embed_many(self, chunks: list[Chunk]) -> list[EmbeddedChunk]:
        """Lanzar un error de la API simulada.

        :param chunks: Chunks recibidos; no se usan.
        :returns: Nunca devuelve.
        :raises RuntimeError: Siempre.
        """
        raise RuntimeError("upstream failure")

    def embed_one(self, text: str) -> list[float]:
        """Lanzar el mismo error que ``embed_many``.

        :param text: Consulta; no se usa.
        :returns: Nunca devuelve.
        :raises RuntimeError: Siempre.
        """
        raise RuntimeError("upstream failure")


def fake_counter(text: str) -> int:
    """Contar palabras como aproximación determinista de tokens.

    :param text: Texto a contar.
    :returns: Número de palabras.
    """
    return len(text.split())


def load_first_budget() -> Budget:
    """Cargar el primer presupuesto del dataset sintético como modelo validado.

    :returns: Un :class:`Budget` válido con varios componentes.
    """
    raw = json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))[0]
    return Budget.model_validate(raw)


def alembic_config() -> Config:
    """Configuración de Alembic apuntando al ``alembic.ini`` del proyecto.

    :returns: Un :class:`alembic.config.Config` con ``script_location`` absoluto.
    """
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "alembic"))
    return config


def run_in_session(action: Callable[[AsyncSession], Awaitable[T]]) -> T:
    """Ejecutar una acción en una sesión nueva y cerrarla al terminar.

    Si la acción lanza una excepción sin hacer ``commit``, al cerrar la sesión se revierte todo.
    ``NullPool`` evita reutilizar conexiones entre ``asyncio.run`` distintos.

    :param action: Función asíncrona que recibe la sesión.
    :returns: Lo que devuelva ``action``.
    """

    async def _run() -> T:
        engine = create_async_engine(str(TEST_DATABASE_URL), poolclass=NullPool)
        try:
            factory = async_sessionmaker(engine, expire_on_commit=False)
            async with factory() as session:
                return await action(session)
        finally:
            await engine.dispose()

    return asyncio.run(_run())


async def scalar_query(session: AsyncSession, sql: str, **params: Any) -> Any:
    """Ejecutar una consulta escalar con parámetros nombrados.

    :param session: Sesión asíncrona.
    :param sql: Sentencia SQL con marcadores ``:nombre``.
    :param params: Valores de los marcadores.
    :returns: El primer valor de la primera fila.
    """
    return (await session.execute(text(sql), params)).scalar_one()


@pytest.fixture(scope="module", autouse=True)
def migrated_schema() -> Iterator[None]:
    """Aplicar las migraciones al empezar el módulo y revertirlas al terminar.

    ``env.py`` lee ``DATABASE_URL``, así que la variable se apunta a la base de tests durante el módulo.

    :returns: Nada; solo prepara y limpia el esquema.
    """
    previous = os.environ.get("DATABASE_URL")
    os.environ["DATABASE_URL"] = str(TEST_DATABASE_URL)
    config = alembic_config()
    try:
        command.upgrade(config, "head")
        yield
        command.downgrade(config, "base")
    finally:
        if previous is None:
            os.environ.pop("DATABASE_URL", None)
        else:
            os.environ["DATABASE_URL"] = previous


@pytest.fixture(autouse=True)
def clean_tables(migrated_schema: None) -> None:
    """Vaciar ``documents`` y ``chunks`` antes de cada test para que sean independientes.

    :param migrated_schema: Fixture de módulo que garantiza el esquema.
    """

    async def truncate(session: AsyncSession) -> None:
        await session.execute(text("TRUNCATE chunks, documents RESTART IDENTITY CASCADE"))
        await session.commit()

    run_in_session(truncate)


def test_ingest_persists_document_and_chunks_with_1536_dimensional_vectors() -> None:
    """Una ingesta crea un documento y un chunk por componente, con vectores de 1536 dimensiones."""
    budget = load_first_budget()
    components = len(budget.components)
    chunker = JSONStructuralChunker(token_counter=fake_counter)

    async def action(session: AsyncSession) -> Any:
        result = await ingest_document(session, chunker, AxisEmbedder(), SOURCE_PATH, "historical_budget", budget)
        chunk_rows = await scalar_query(session, "SELECT count(*) FROM chunks WHERE document_id = :d", d=result.document_id)
        dims = await scalar_query(
            session, "SELECT min(vector_dims(embedding)) FROM chunks WHERE document_id = :d", d=result.document_id
        )
        return result, chunk_rows, dims

    result, chunk_rows, dims = run_in_session(action)

    assert result.chunks_created == components
    assert result.embedding_dimension == VECTOR_LEN
    assert chunk_rows == components
    assert dims == VECTOR_LEN


def test_search_orders_chunks_by_cosine_distance_ascending() -> None:
    """La búsqueda devuelve primero los chunks de distancia 0.0 y después los de 1.0, en orden creciente."""
    budget = load_first_budget()
    components = len(budget.components)
    assert components >= 3, "el primer presupuesto del dataset debe tener al menos 3 componentes"
    chunker = JSONStructuralChunker(token_counter=fake_counter)

    async def action(session: AsyncSession) -> list[Any]:
        await ingest_document(session, chunker, AxisEmbedder(), SOURCE_PATH, "historical_budget", budget)
        return await search_chunks(session, AxisEmbedder(), "consulta cualquiera", k=components)

    results = run_in_session(action)

    distances = [result.distance for result in results]
    matching = len([index for index in range(components) if index % 3 == 0])
    assert len(results) == components
    assert distances == sorted(distances)
    assert distances[:matching] == pytest.approx([0.0] * matching, abs=1e-6)
    assert distances[matching:] == pytest.approx([1.0] * (components - matching))


def test_second_ingest_of_the_same_source_path_is_detected() -> None:
    """Ingerir dos veces el mismo ``source_path`` lanza ``DocumentAlreadyIngestedError`` con el id original."""
    budget = load_first_budget()
    chunker = JSONStructuralChunker(token_counter=fake_counter)

    async def action(session: AsyncSession) -> tuple[int, int | None, int]:
        first = await ingest_document(session, chunker, AxisEmbedder(), SOURCE_PATH, "historical_budget", budget)
        duplicate_id: int | None = None
        try:
            await ingest_document(session, chunker, AxisEmbedder(), SOURCE_PATH, "historical_budget", budget)
        except DocumentAlreadyIngestedError as exc:
            duplicate_id = exc.document_id
        documents = await scalar_query(session, "SELECT count(*) FROM documents")
        return first.document_id, duplicate_id, documents

    first_id, duplicate_id, documents = run_in_session(action)

    assert duplicate_id == first_id
    assert documents == 1


def test_embedder_failure_leaves_no_orphan_document() -> None:
    """Si el embedder falla, el documento que ya estaba flusheado se revierte: no queda fila huérfana."""
    budget = load_first_budget()
    chunker = JSONStructuralChunker(token_counter=fake_counter)

    async def failing_ingest(session: AsyncSession) -> None:
        with pytest.raises(RuntimeError, match="upstream failure"):
            await ingest_document(session, chunker, FailingEmbedder(), SOURCE_PATH, "historical_budget", budget)

    run_in_session(failing_ingest)

    async def count_documents(session: AsyncSession) -> int:
        return await scalar_query(session, "SELECT count(*) FROM documents")

    assert run_in_session(count_documents) == 0


def test_deleting_a_document_cascades_to_its_chunks() -> None:
    """Borrar un documento elimina sus chunks gracias a ``ON DELETE CASCADE``."""
    budget = load_first_budget()
    chunker = JSONStructuralChunker(token_counter=fake_counter)

    async def action(session: AsyncSession) -> tuple[int, int]:
        result = await ingest_document(session, chunker, AxisEmbedder(), SOURCE_PATH, "historical_budget", budget)
        await session.execute(text("DELETE FROM documents WHERE id = :d"), {"d": result.document_id})
        await session.commit()
        remaining = await scalar_query(session, "SELECT count(*) FROM chunks WHERE document_id = :d", d=result.document_id)
        return result.chunks_created, remaining

    created, remaining = run_in_session(action)

    assert created > 0
    assert remaining == 0
