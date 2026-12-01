#!/usr/bin/env python
"""Comparar dos textos por similitud coseno de sus embeddings de OpenAI.

Ejecución desde la raíz del proyecto::

    uv run python scripts/compare.py --text-a "OAuth 2.0 authentication backend for fintech" \\
        --text-b "JWT-based authorization service for banking app"

Salida esperada::

    Text A: OAuth 2.0 authentication backend for fintech
    Text B: JWT-based authorization service for banking app
    Cosine similarity: 0.8421

La similitud se calcula a mano con la biblioteca estándar, sin numpy.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Sequence
from pathlib import Path

# Permite ejecutar el script directamente sin instalar el paquete ``app``.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.embedding_pipeline.embedder import OpenAIEmbedder  # noqa: E402


def cosine_similarity(vector_a: Sequence[float], vector_b: Sequence[float]) -> float:
    """Calcular la similitud coseno entre dos vectores.

    Es el producto escalar dividido por el producto de las normas euclídeas.

    :param vector_a: Primer vector.
    :param vector_b: Segundo vector, de la misma dimensión que el primero.
    :returns: Valor en el intervalo [-1, 1]; 1 significa misma dirección.
    :raises ValueError: Si los vectores están vacíos, tienen dimensiones distintas o alguno es el vector cero.
    """
    if len(vector_a) != len(vector_b):
        raise ValueError(f"dimension mismatch: {len(vector_a)} != {len(vector_b)}")
    if not vector_a:
        raise ValueError("empty vectors have no cosine similarity")

    dot_product = sum(x * y for x, y in zip(vector_a, vector_b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in vector_a))
    norm_b = math.sqrt(sum(y * y for y in vector_b))
    if norm_a == 0 or norm_b == 0:
        raise ValueError("cosine similarity is undefined for a zero vector")
    return dot_product / (norm_a * norm_b)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Leer los argumentos de línea de comandos.

    :param argv: Argumentos a parsear; si es ``None`` se usan los de ``sys.argv``.
    :returns: Namespace con ``text_a`` y ``text_b``.
    """
    parser = argparse.ArgumentParser(description="Similitud coseno entre dos textos.")
    parser.add_argument("--text-a", required=True, help="Primer texto a comparar.")
    parser.add_argument("--text-b", required=True, help="Segundo texto a comparar.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Embeber los dos textos, calcular su similitud coseno e imprimir el resultado.

    :param argv: Argumentos de línea de comandos; si es ``None`` se usan los de ``sys.argv``.
    :returns: Código de salida 0 si todo va bien.
    """
    args = parse_args(argv)
    embedder = OpenAIEmbedder()
    vector_a = embedder.embed_one(args.text_a)
    vector_b = embedder.embed_one(args.text_b)
    score = cosine_similarity(vector_a, vector_b)

    print(f"Text A: {args.text_a}")
    print(f"Text B: {args.text_b}")
    print(f"Cosine similarity: {score:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
