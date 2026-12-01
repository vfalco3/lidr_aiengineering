"""Chunker estructural para presupuestos históricos.

Cada :class:`~app.embedding_pipeline.schemas.BudgetComponent` produce exactamente
un :class:`~app.embedding_pipeline.schemas.Chunk`. El texto que se embebe antepone
el contexto del presupuesto padre, de modo que un componente como "Authentication
backend" conserve su sector, año y proyecto.

No se aplica overlap ni troceado de longitud fija: la estructura del JSON ya
delimita las unidades, y una descripción larga se trata como un dato a discutir,
no como algo que partir automáticamente.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import Any

from app.embedding_pipeline.schemas import BUDGET_COMPONENT_CHUNK_TYPE, Budget, BudgetComponent, Chunk

#: Modelo cuyo tokenizador se usa para contar tokens.
TOKENIZER_MODEL = "text-embedding-3-small"

#: Función que recibe un texto y devuelve su número de tokens.
TokenCounter = Callable[[str], int]


@lru_cache(maxsize=1)
def _default_token_counter() -> TokenCounter:
    """Construir un contador de tokens basado en tiktoken para el modelo de embeddings.

    El import de tiktoken es diferido para que los módulos del pipeline puedan
    importarse sin cargar el tokenizador cuando se inyecta otro contador. La
    codificación se crea una sola vez por proceso porque cargarla es costoso.

    :returns: Una función que devuelve el número de tokens de un texto.
    """
    import tiktoken

    encoding = tiktoken.encoding_for_model(TOKENIZER_MODEL)
    return lambda text: len(encoding.encode(text))


class JSONStructuralChunker:
    """Convierte presupuestos en chunks, uno por componente.

    :param token_counter: Función opcional que cuenta tokens. Si no se indica, se usa
        tiktoken con la codificación de ``text-embedding-3-small``. Los tests inyectan
        un contador falso para no depender del tokenizador.
    """

    def __init__(self, token_counter: TokenCounter | None = None) -> None:
        """Guardar el contador de tokens que se usará para ``token_count``.

        :param token_counter: Contador opcional; si es ``None`` se usa tiktoken.
        """
        self._count_tokens: TokenCounter = token_counter or _default_token_counter()

    def chunk(self, budgets: list[Budget]) -> list[Chunk]:
        """Generar un chunk por cada componente de cada presupuesto.

        Los chunks salen en el mismo orden en que aparecen los presupuestos y sus componentes.

        :param budgets: Presupuestos ya validados, normalmente desde ``IngestDocumentRequest``.
        :returns: Lista de :class:`~app.embedding_pipeline.schemas.Chunk`, uno por componente.
        """
        chunks: list[Chunk] = []
        for budget in budgets:
            for component in budget.components:
                text = self._render_text(budget, component)
                chunks.append(
                    Chunk(
                        chunk_id=f"{budget.budget_id}::{component.component_id}",
                        text=text,
                        metadata=self._build_metadata(budget, component),
                        token_count=self._count_tokens(text),
                        chunk_type=BUDGET_COMPONENT_CHUNK_TYPE,
                    )
                )
        return chunks

    @staticmethod
    def _render_text(budget: Budget, component: BudgetComponent) -> str:
        """Renderizar el texto que se embebe: contexto del padre seguido del componente.

        :param budget: Presupuesto padre del componente.
        :param component: Componente a representar.
        :returns: Texto legible con el formato definido para el pipeline.
        """
        return (
            f"[Project: {budget.project_summary}]\n"
            f"[Client sector: {budget.client_metadata.sector} | Year: {budget.year} "
            f"| Main tech: {budget.main_technology}]\n"
            "\n"
            f"Component: {component.name}\n"
            f"Description: {component.description}\n"
            f"Tech stack: {', '.join(component.tech_stack)}\n"
            f"Complexity: {component.complexity}\n"
            f"Estimated hours: {component.estimated_hours}"
        )

    @staticmethod
    def _build_metadata(budget: Budget, component: BudgetComponent) -> dict[str, Any]:
        """Construir los campos filtrables que viajan con el chunk sin embeberse.

        :param budget: Presupuesto padre del componente.
        :param component: Componente del chunk.
        :returns: Diccionario con los campos filtrables del chunk.
        """
        return {
            "budget_id": budget.budget_id,
            "component_id": component.component_id,
            "client_name": budget.client_metadata.name,
            "client_sector": budget.client_metadata.sector,
            "client_country": budget.client_metadata.country,
            "main_technology": budget.main_technology,
            "year": budget.year,
            "complexity": component.complexity,
            "estimated_hours": component.estimated_hours,
        }
