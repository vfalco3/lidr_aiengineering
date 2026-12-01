"""Modelos Pydantic del pipeline de embeddings.

Los modelos reflejan el esquema JSON de presupuestos históricos y los payloads
de ``POST /embeddings/ingest``. Los nombres de campos están en inglés.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

#: Universo cerrado de sectores presentes en el dataset de ejemplo.
Sector = Literal["finance", "ecommerce", "healthcare", "industrial"]

#: Complejidad declarada de un componente del presupuesto.
Complexity = Literal["low", "medium", "high"]


class ClientMetadata(BaseModel):
    """Datos del cliente asociados a un presupuesto.

    :ivar name: Nombre comercial del cliente.
    :ivar sector: Sector del cliente, dentro del universo cerrado :data:`Sector`.
    :ivar country: Código ISO 3166-1 alfa-2 en mayúsculas, por ejemplo ``"ES"``.
    """

    name: str = Field(min_length=1)
    sector: Sector
    country: str = Field(pattern=r"^[A-Z]{2}$")


class BudgetComponent(BaseModel):
    """Un componente de un presupuesto histórico.

    :ivar component_id: Identificador del componente dentro de su presupuesto, por ejemplo ``"AUTH-001"``.
    :ivar name: Nombre corto del componente.
    :ivar description: Descripción libre; se incluye íntegra en el texto a embeber.
    :ivar tech_stack: Tecnologías usadas por el componente.
    :ivar estimated_hours: Horas estimadas, enteras y no negativas.
    :ivar complexity: Complejidad declarada.
    :ivar dependencies: Identificadores de otros componentes del mismo presupuesto.
    """

    component_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    tech_stack: list[str] = Field(default_factory=list)
    estimated_hours: int = Field(ge=0)
    complexity: Complexity
    dependencies: list[str] = Field(default_factory=list)


class Budget(BaseModel):
    """Presupuesto histórico completo.

    :ivar budget_id: Identificador con formato ``BUD-AAAA-NNN``, por ejemplo ``"BUD-2024-014"``.
    :ivar client_metadata: Datos del cliente.
    :ivar project_summary: Resumen del proyecto en una frase.
    :ivar main_technology: Tecnología principal del proyecto.
    :ivar year: Año del presupuesto, entre 2000 y 2100.
    :ivar total_estimated_hours: Horas totales declaradas en el presupuesto.
    :ivar components: Componentes del presupuesto; debe haber al menos uno.
    """

    budget_id: str = Field(pattern=r"^BUD-\d{4}-\d{3}$")
    client_metadata: ClientMetadata
    project_summary: str = Field(min_length=1)
    main_technology: str = Field(min_length=1)
    year: int = Field(ge=2000, le=2100)
    total_estimated_hours: int = Field(ge=0)
    components: list[BudgetComponent] = Field(min_length=1)

    @field_validator("components")
    @classmethod
    def component_ids_must_be_unique(cls, components: list[BudgetComponent]) -> list[BudgetComponent]:
        """Rechazar presupuestos con dos componentes que comparten ``component_id``.

        Un identificador repetido rompería la trazabilidad de ``chunk_id``, así que
        se detecta en la validación y no en el chunker.

        :param components: Componentes ya validados individualmente.
        :returns: La misma lista si todos los identificadores son únicos.
        :raises ValueError: Si algún ``component_id`` aparece más de una vez.
        """
        seen: set[str] = set()
        for component in components:
            if component.component_id in seen:
                raise ValueError(f"duplicate component_id: {component.component_id}")
            seen.add(component.component_id)
        return components


class Chunk(BaseModel):
    """Fragmento listo para embeber.

    :ivar chunk_id: Identificador trazable con formato ``{budget_id}::{component_id}``.
    :ivar text: Texto que se enviará a la API de embeddings.
    :ivar metadata: Campos filtrables que viajan con el chunk pero no se embeben.
    :ivar token_count: Número de tokens de ``text`` según tiktoken.
    """

    chunk_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)
    token_count: int = Field(ge=0)


class EmbeddedChunk(Chunk):
    """Chunk con su vector de embedding.

    :ivar embedding: Vector devuelto por el modelo, con 1536 dimensiones por defecto.
    """

    embedding: list[float] = Field(min_length=1)


class IngestRequest(BaseModel):
    """Payload de entrada de ``POST /embeddings/ingest``.

    :ivar budgets: Presupuestos a procesar; no puede estar vacío.
    """

    budgets: list[Budget] = Field(min_length=1)


class IngestStats(BaseModel):
    """Estadísticas agregadas de una ingesta.

    :ivar total_budgets: Número de presupuestos recibidos.
    :ivar total_chunks: Número de chunks generados y vectorizados.
    :ivar total_tokens: Suma de ``token_count`` de todos los chunks.
    :ivar estimated_cost_usd: Coste estimado en USD según :data:`app.embedding_pipeline.embedder.PRICE_USD_PER_MILLION_TOKENS`.
    """

    total_budgets: int = Field(ge=0)
    total_chunks: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    estimated_cost_usd: float = Field(ge=0)


class IngestResponse(BaseModel):
    """Respuesta de ``POST /embeddings/ingest``.

    :ivar chunks: Chunks vectorizados, en el mismo orden que la entrada.
    :ivar stats: Estadísticas agregadas.
    """

    chunks: list[EmbeddedChunk]
    stats: IngestStats
