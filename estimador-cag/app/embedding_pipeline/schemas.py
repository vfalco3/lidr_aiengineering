"""Modelos Pydantic del pipeline de embeddings.

Los modelos reflejan el esquema JSON de presupuestos históricos y los payloads
de ``POST /embeddings/ingest`` y ``POST /search``. Los nombres de campos están en inglés.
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


#: Tipo de chunk que produce el chunker estructural; se persiste en ``chunks.chunk_type``.
BUDGET_COMPONENT_CHUNK_TYPE = "budget_component"


class Chunk(BaseModel):
    """Fragmento listo para embeber.

    :ivar chunk_id: Identificador trazable con formato ``{budget_id}::{component_id}``.
    :ivar text: Texto que se enviará a la API de embeddings.
    :ivar metadata: Campos filtrables que viajan con el chunk pero no se embeben.
    :ivar token_count: Número de tokens de ``text`` según tiktoken.
    :ivar chunk_type: Tipo de chunk; el chunker estructural produce ``budget_component``.
    """

    chunk_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)
    token_count: int = Field(ge=0)
    chunk_type: str = Field(default=BUDGET_COMPONENT_CHUNK_TYPE, min_length=1, max_length=50)


class EmbeddedChunk(Chunk):
    """Chunk con su vector de embedding.

    :ivar embedding: Vector devuelto por el modelo, con 1536 dimensiones por defecto.
    """

    embedding: list[float] = Field(min_length=1)


class IngestDocumentRequest(BaseModel):
    """Payload de ``POST /embeddings/ingest``: un presupuesto completo como documento.

    :ivar source_path: Ruta de origen del presupuesto; es la clave de deduplicación.
    :ivar document_type: Tipo de documento, por ejemplo ``historical_budget``.
    :ivar content: Presupuesto completo, validado con :class:`Budget`.
    """

    source_path: str = Field(min_length=1)
    document_type: str = Field(min_length=1, max_length=50)
    content: Budget


class IngestDocumentResponse(BaseModel):
    """Respuesta 200 de ``POST /embeddings/ingest``: identificadores y métricas, sin vectores.

    :ivar document_id: Identificador del documento creado en ``documents``.
    :ivar chunks_created: Número de filas insertadas en ``chunks``.
    :ivar embedding_dimension: Dimensión de los vectores persistidos.
    :ivar ingestion_time_ms: Tiempo total de la ingesta en milisegundos.
    """

    document_id: int = Field(ge=1)
    chunks_created: int = Field(ge=0)
    embedding_dimension: int = Field(ge=1)
    ingestion_time_ms: int = Field(ge=0)


class IngestConflictResponse(BaseModel):
    """Cuerpo de la respuesta 409 cuando ya existe un documento con el mismo ``source_path``.

    :ivar detail: Mensaje fijo ``Document already ingested``.
    :ivar document_id: Identificador del documento que ya existe.
    """

    detail: str
    document_id: int


class SearchRequest(BaseModel):
    """Payload de ``POST /search``.

    :ivar query: Texto de la consulta semántica.
    :ivar k: Número de chunks más cercanos a devolver, entre 1 y 100.
    """

    query: str = Field(min_length=1)
    k: int = Field(default=5, ge=1, le=100)


class SearchResult(BaseModel):
    """Un resultado de búsqueda. ``chunk_id`` es el identificador numérico de la tabla ``chunks``.

    :ivar chunk_id: Clave primaria de la fila en ``chunks``.
    :ivar document_id: Documento al que pertenece el chunk.
    :ivar chunk_type: Tipo de chunk.
    :ivar content: Texto del chunk tal como se persistió.
    :ivar distance: Distancia coseno entre la consulta y el chunk; menor es más parecido.
    :ivar metadata: Metadatos JSONB del chunk.
    """

    chunk_id: int
    document_id: int
    chunk_type: str
    content: str
    distance: float
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchResponse(BaseModel):
    """Respuesta de ``POST /search``.

    :ivar query: Consulta recibida, sin modificar.
    :ivar k: Número de resultados pedido.
    :ivar search_time_ms: Tiempo de embeber la consulta y ejecutar el SQL, en milisegundos.
    :ivar results: Chunks ordenados por distancia coseno ascendente.
    """

    query: str
    k: int
    search_time_ms: int = Field(ge=0)
    results: list[SearchResult]
