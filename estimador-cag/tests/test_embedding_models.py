"""Tests del esquema ORM, del SQL de búsqueda y de la migración inicial, sin base de datos.

Comprueban la definición de tablas, el operador de distancia que genera
``build_search_statement`` y el SQL que produce Alembic en modo offline.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy.dialects import postgresql

from app.embedding_pipeline.chunker import JSONStructuralChunker
from app.embedding_pipeline.models import VECTOR_DIMENSIONS, Base, ChunkRow, Document
from app.embedding_pipeline.schemas import BUDGET_COMPONENT_CHUNK_TYPE, Budget
from app.embedding_pipeline.service import build_search_statement

ROOT = Path(__file__).resolve().parents[1]
ALEMBIC_INI = ROOT / "alembic.ini"
SAMPLE_PATH = ROOT / "data" / "budgets_sample.json"


def alembic_config() -> Config:
    """Configuración de Alembic apuntando al ``alembic.ini`` del proyecto.

    :returns: Un :class:`alembic.config.Config` con ``script_location`` absoluto.
    """
    config = Config(str(ALEMBIC_INI))
    config.set_main_option("script_location", str(ROOT / "alembic"))
    return config


def test_schema_has_exactly_the_two_tables_with_the_agreed_columns() -> None:
    """El esquema tiene ``documents`` y ``chunks`` con las columnas acordadas."""
    assert set(Base.metadata.tables) == {"documents", "chunks"}
    assert {column.name for column in Document.__table__.columns} == {
        "id", "source_path", "document_type", "ingested_at", "metadata",
    }
    assert {column.name for column in ChunkRow.__table__.columns} == {
        "id", "document_id", "chunk_type", "content", "embedding", "metadata", "created_at",
    }


def test_embedding_column_is_a_vector_of_the_model_dimension() -> None:
    """La columna ``embedding`` es ``vector(1536)``, la dimensión de text-embedding-3-small."""
    assert ChunkRow.__table__.c.embedding.type.dim == 1536 == VECTOR_DIMENSIONS


def test_chunks_reference_documents_with_on_delete_cascade() -> None:
    """Borrar un documento borra sus chunks: la clave foránea tiene ``ON DELETE CASCADE``."""
    foreign_keys = list(ChunkRow.__table__.c.document_id.foreign_keys)

    assert len(foreign_keys) == 1
    assert foreign_keys[0].column.table.name == "documents"
    assert foreign_keys[0].ondelete == "CASCADE"


def test_search_statement_uses_cosine_distance_operator_and_limit() -> None:
    """La consulta usa el operador coseno ``<=>``, ordena por distancia y aplica el límite ``k``."""
    statement = build_search_statement([0.0] * 1536, k=5)
    compiled = statement.compile(dialect=postgresql.dialect())
    sql = str(compiled)

    assert "<=>" in sql
    assert "ORDER BY" in sql and "LIMIT" in sql
    assert "<->" not in sql and "<#>" not in sql
    assert 5 in compiled.params.values()


def test_chunker_marks_every_chunk_as_budget_component() -> None:
    """El chunker estructural etiqueta todos sus chunks como ``budget_component``.

    Con el primer presupuesto del dataset, cada chunk lleva el tipo que se persiste en ``chunks.chunk_type``.
    """
    budgets = [Budget.model_validate(item) for item in json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))[:1]]

    chunks = JSONStructuralChunker(token_counter=lambda text: len(text.split())).chunk(budgets)

    assert chunks
    assert all(chunk.chunk_type == BUDGET_COMPONENT_CHUNK_TYPE for chunk in chunks)


def test_offline_migration_creates_extension_tables_and_non_vector_indexes(monkeypatch: pytest.MonkeyPatch) -> None:
    """El SQL offline de la migración crea la extensión, las dos tablas y los índices, sin índice vectorial.

    :param monkeypatch: Fixture para fijar ``DATABASE_URL`` durante el test.
    """
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://estimator:estimator@localhost:5432/estimator")
    buffer = io.StringIO()
    config = alembic_config()
    config.output_buffer = buffer

    command.upgrade(config, "head", sql=True)

    sql = buffer.getvalue()
    lowered = sql.lower()
    assert "CREATE EXTENSION IF NOT EXISTS vector" in sql
    assert "CREATE TABLE documents" in sql
    assert "CREATE TABLE chunks" in sql
    assert "vector(1536)" in lowered
    assert "on delete cascade" in lowered
    assert "ix_documents_source_path" in sql
    assert "ix_chunks_metadata_gin" in sql and "using gin" in lowered
    assert "hnsw" not in lowered and "ivfflat" not in lowered
