"""Tests de los modelos Pydantic del pipeline de embeddings.

Usan el dataset sintético ``data/budgets_sample.json`` y copias modificadas de un
presupuesto válido para comprobar cada regla de validación.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from app.embedding_pipeline.schemas import (
    BUDGET_COMPONENT_CHUNK_TYPE,
    Budget,
    Chunk,
    EmbeddedChunk,
    IngestDocumentRequest,
    SearchRequest,
)

SAMPLE_PATH = Path(__file__).resolve().parents[1] / "data" / "budgets_sample.json"


def load_sample_raw() -> list[dict[str, Any]]:
    """Leer el dataset de ejemplo tal cual, sin validar.

    :returns: Lista de presupuestos como diccionarios.
    """
    return json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))


def valid_budget_dict() -> dict[str, Any]:
    """Devolver una copia independiente de un presupuesto válido del dataset.

    :returns: Diccionario de un presupuesto válido, listo para modificar en cada test.
    """
    return copy.deepcopy(load_sample_raw()[0])


def test_sample_file_validates_as_budgets() -> None:
    """Los 15 presupuestos del dataset deben validar y cubrir los cuatro sectores."""
    budgets = [Budget.model_validate(item) for item in load_sample_raw()]

    assert len(budgets) == 15
    assert len({budget.budget_id for budget in budgets}) == 15
    assert {budget.client_metadata.sector for budget in budgets} == {
        "finance",
        "ecommerce",
        "healthcare",
        "industrial",
    }


def test_sample_total_hours_equal_sum_of_components() -> None:
    """En el dataset de ejemplo, ``total_estimated_hours`` coincide con la suma de componentes."""
    for item in load_sample_raw():
        budget = Budget.model_validate(item)
        assert budget.total_estimated_hours == sum(c.estimated_hours for c in budget.components), budget.budget_id


def test_invalid_sector_is_rejected() -> None:
    """Un sector fuera del universo cerrado debe fallar la validación."""
    data = valid_budget_dict()
    data["client_metadata"]["sector"] = "education"

    with pytest.raises(ValidationError):
        Budget.model_validate(data)


@pytest.mark.parametrize("bad_id", ["BUD-24-1", "bud-2024-014", "BUD-2024-14", ""])
def test_invalid_budget_id_format_is_rejected(bad_id: str) -> None:
    """El identificador debe tener el formato ``BUD-AAAA-NNN``.

    :param bad_id: Identificador con formato incorrecto.
    """
    data = valid_budget_dict()
    data["budget_id"] = bad_id

    with pytest.raises(ValidationError):
        Budget.model_validate(data)


def test_duplicate_component_id_is_rejected() -> None:
    """Dos componentes con el mismo ``component_id`` dentro del presupuesto deben rechazarse."""
    data = valid_budget_dict()
    data["components"].append(copy.deepcopy(data["components"][0]))

    with pytest.raises(ValidationError, match="duplicate component_id: AUTH-001"):
        Budget.model_validate(data)


def test_budget_requires_at_least_one_component() -> None:
    """Un presupuesto sin componentes no tiene nada que chunkear y debe rechazarse."""
    data = valid_budget_dict()
    data["components"] = []

    with pytest.raises(ValidationError):
        Budget.model_validate(data)


def test_negative_hours_are_rejected() -> None:
    """Las horas estimadas no pueden ser negativas."""
    data = valid_budget_dict()
    data["components"][0]["estimated_hours"] = -1

    with pytest.raises(ValidationError):
        Budget.model_validate(data)


def test_invalid_complexity_is_rejected() -> None:
    """La complejidad solo admite ``low``, ``medium`` o ``high``."""
    data = valid_budget_dict()
    data["components"][0]["complexity"] = "very_high"

    with pytest.raises(ValidationError):
        Budget.model_validate(data)


@pytest.mark.parametrize("year", [1999, 2101])
def test_year_outside_range_is_rejected(year: int) -> None:
    """El año debe estar entre 2000 y 2100.

    :param year: Año fuera del rango permitido.
    """
    data = valid_budget_dict()
    data["year"] = year

    with pytest.raises(ValidationError):
        Budget.model_validate(data)


@pytest.mark.parametrize("country", ["es", "ESP", "E"])
def test_country_must_be_two_uppercase_letters(country: str) -> None:
    """El país es un código ISO alfa-2 en mayúsculas.

    :param country: Código de país incorrecto.
    """
    data = valid_budget_dict()
    data["client_metadata"]["country"] = country

    with pytest.raises(ValidationError):
        Budget.model_validate(data)


def test_ingest_document_request_requires_source_path() -> None:
    """La petición de ingesta necesita ``source_path``; sin él no es válida."""
    with pytest.raises(ValidationError):
        IngestDocumentRequest(document_type="historical_budget", content=Budget.model_validate(valid_budget_dict()))


def test_ingest_document_request_accepts_a_full_budget() -> None:
    """Un documento con ruta, tipo y presupuesto válido se acepta y conserva el presupuesto."""
    request = IngestDocumentRequest(
        source_path="data/budgets/BUD-2024-001.json",
        document_type="historical_budget",
        content=Budget.model_validate(valid_budget_dict()),
    )

    assert request.content.budget_id == "BUD-2024-001"
    assert len(request.content.components) == len(valid_budget_dict()["components"])


def test_search_request_defaults_k_to_five_and_rejects_out_of_range() -> None:
    """``k`` vale 5 por defecto y debe estar entre 1 y 100."""
    assert SearchRequest(query="texto").k == 5

    with pytest.raises(ValidationError):
        SearchRequest(query="texto", k=0)
    with pytest.raises(ValidationError):
        SearchRequest(query="texto", k=101)


def test_chunk_type_defaults_to_budget_component() -> None:
    """Un chunk sin tipo explícito queda marcado como ``budget_component``."""
    chunk = Chunk(chunk_id="BUD-2024-001::AUTH-001", text="x", token_count=1)

    assert chunk.chunk_type == BUDGET_COMPONENT_CHUNK_TYPE == "budget_component"


def test_chunk_rejects_negative_token_count() -> None:
    """El recuento de tokens no puede ser negativo."""
    with pytest.raises(ValidationError):
        Chunk(chunk_id="BUD-2024-001::AUTH-001", text="x", token_count=-1)


def test_embedded_chunk_requires_an_embedding() -> None:
    """Un ``EmbeddedChunk`` sin vector no es válido; con vector sí."""
    with pytest.raises(ValidationError):
        EmbeddedChunk(chunk_id="BUD-2024-001::AUTH-001", text="x", token_count=1)

    chunk = EmbeddedChunk(
        chunk_id="BUD-2024-001::AUTH-001",
        text="x",
        token_count=1,
        embedding=[0.1, 0.2],
    )
    assert chunk.embedding == [0.1, 0.2]
