"""Tests del chunker estructural con un contador de tokens determinista.

Los tests inyectan un contador que cuenta palabras, así no hace falta descargar
el tokenizador de tiktoken para ejecutarlos.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.embedding_pipeline import chunker as chunker_module
from app.embedding_pipeline.chunker import JSONStructuralChunker
from app.embedding_pipeline.schemas import Budget

SAMPLE_PATH = Path(__file__).resolve().parents[1] / "data" / "budgets_sample.json"


def fake_token_counter(text: str) -> int:
    """Contar palabras separadas por espacios como aproximación determinista de tokens.

    :param text: Texto a contar.
    :returns: Número de palabras del texto.
    """
    return len(text.split())


def load_sample_budgets() -> list[Budget]:
    """Cargar y validar el dataset de ejemplo.

    :returns: Los 15 presupuestos validados.
    """
    raw = json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))
    return [Budget.model_validate(item) for item in raw]


def make_budget(components: list[dict], description_override: str | None = None) -> Budget:
    """Construir un presupuesto mínimo de prueba con los componentes indicados.

    :param components: Lista de componentes como diccionarios; se completan los campos ausentes.
    :param description_override: Si se indica, reemplaza la descripción del primer componente.
    :returns: Presupuesto validado listo para chunkear.
    """
    built = []
    for index, component in enumerate(components):
        base = {
            "component_id": f"COMP-{index + 1:03d}",
            "name": f"Component {index + 1}",
            "description": f"Description of component {index + 1}.",
            "tech_stack": ["python_fastapi"],
            "estimated_hours": 10,
            "complexity": "low",
            "dependencies": [],
        }
        built.append({**base, **component})
    if description_override is not None:
        built[0]["description"] = description_override
    return Budget.model_validate(
        {
            "budget_id": "BUD-2024-900",
            "client_metadata": {"name": "Cliente de prueba", "sector": "industrial", "country": "ES"},
            "project_summary": "Proyecto de prueba",
            "main_technology": "python_fastapi",
            "year": 2024,
            "total_estimated_hours": 10 * len(built),
            "components": built,
        }
    )


@pytest.fixture
def chunker() -> JSONStructuralChunker:
    """Chunker con el contador falso inyectado.

    :returns: Instancia de :class:`JSONStructuralChunker` lista para usar en los tests.
    """
    return JSONStructuralChunker(token_counter=fake_token_counter)


def test_one_chunk_per_component(chunker: JSONStructuralChunker) -> None:
    """Cada componente del dataset produce exactamente un chunk.

    :param chunker: Chunker con contador falso.
    """
    budgets = load_sample_budgets()

    chunks = chunker.chunk(budgets)

    assert len(chunks) == sum(len(budget.components) for budget in budgets)


def test_chunk_ids_are_traceable_and_unique(chunker: JSONStructuralChunker) -> None:
    """El ``chunk_id`` sigue el formato ``{budget_id}::{component_id}`` y no se repite.

    :param chunker: Chunker con contador falso.
    """
    chunks = chunker.chunk(load_sample_budgets())

    assert chunks[0].chunk_id == "BUD-2024-001::AUTH-001"
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)


def test_text_matches_documented_layout(chunker: JSONStructuralChunker) -> None:
    """El texto embebido sigue exactamente el formato definido para el pipeline.

    :param chunker: Chunker con contador falso.
    """
    budget = make_budget([{"component_id": "AUTH-001", "name": "OAuth backend", "description": "Flows.", "tech_stack": ["ruby_on_rails", "redis"], "estimated_hours": 120, "complexity": "high"}])
    budget = budget.model_copy(update={"project_summary": "Mobile banking API", "year": 2024, "main_technology": "ruby_on_rails"})
    budget.client_metadata.sector = "finance"

    chunk = chunker.chunk([budget])[0]

    expected = (
        "[Project: Mobile banking API]\n"
        "[Client sector: finance | Year: 2024 | Main tech: ruby_on_rails]\n"
        "\n"
        "Component: OAuth backend\n"
        "Description: Flows.\n"
        "Tech stack: ruby_on_rails, redis\n"
        "Complexity: high\n"
        "Estimated hours: 120"
    )
    assert chunk.text == expected


def test_metadata_contains_required_filterable_fields(chunker: JSONStructuralChunker) -> None:
    """La metadata incluye los campos filtrables exigidos y sus valores coinciden con el presupuesto.

    :param chunker: Chunker con contador falso.
    """
    budget = load_sample_budgets()[0]

    chunk = chunker.chunk([budget])[0]

    required = {"budget_id", "component_id", "client_sector", "main_technology", "year", "complexity", "estimated_hours"}
    assert required <= set(chunk.metadata)
    assert chunk.metadata["budget_id"] == "BUD-2024-001"
    assert chunk.metadata["component_id"] == "AUTH-001"
    assert chunk.metadata["client_sector"] == "finance"
    assert chunk.metadata["estimated_hours"] == 120


def test_metadata_is_not_embedded_in_text(chunker: JSONStructuralChunker) -> None:
    """Los campos de metadata viajan con el chunk pero no aparecen en el texto embebido.

    :param chunker: Chunker con contador falso.
    """
    chunk = chunker.chunk([load_sample_budgets()[0]])[0]

    assert "BUD-2024-001" not in chunk.text
    assert "FintechCorp" not in chunk.text


def test_token_count_uses_the_injected_counter(chunker: JSONStructuralChunker) -> None:
    """``token_count`` es el resultado del contador aplicado al texto del chunk.

    :param chunker: Chunker con contador falso.
    """
    for chunk in chunker.chunk(load_sample_budgets()):
        assert chunk.token_count == fake_token_counter(chunk.text)


def test_default_counter_is_used_when_none_is_injected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sin contador inyectado, el chunker usa el contador por defecto del módulo.

    :param monkeypatch: Fixture de pytest para sustituir el contador por defecto.
    """
    monkeypatch.setattr(chunker_module, "_default_token_counter", lambda: fake_token_counter)

    chunker = JSONStructuralChunker()
    chunk = chunker.chunk([load_sample_budgets()[0]])[0]

    assert chunk.token_count == fake_token_counter(chunk.text)


def test_long_description_stays_in_a_single_chunk(chunker: JSONStructuralChunker) -> None:
    """Una descripción muy larga no se trocea: el componente sigue siendo un único chunk.

    :param chunker: Chunker con contador falso.
    """
    long_description = " ".join(f"word{i}" for i in range(5000))
    budget = make_budget([{}], description_override=long_description)

    chunks = chunker.chunk([budget])

    assert len(chunks) == 1
    assert long_description in chunks[0].text


def test_chunks_do_not_bleed_into_neighbouring_components(chunker: JSONStructuralChunker) -> None:
    """Cada chunk contiene solo los detalles de su propio componente, sin overlap.

    :param chunker: Chunker con contador falso.
    """
    budget = make_budget([{"name": "Alpha service"}, {"name": "Beta service"}])

    first, second = chunker.chunk([budget])

    assert "Alpha service" in first.text
    assert "Beta service" not in first.text
    assert "Beta service" in second.text
    assert "Alpha service" not in second.text


def test_empty_budget_list_returns_no_chunks(chunker: JSONStructuralChunker) -> None:
    """Sin presupuestos no se generan chunks.

    :param chunker: Chunker con contador falso.
    """
    assert chunker.chunk([]) == []
