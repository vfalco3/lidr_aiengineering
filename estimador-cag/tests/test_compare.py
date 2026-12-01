"""Tests del script ``scripts/compare.py``: similitud coseno y salida por consola.

El embedder se sustituye por un doble para no llamar a OpenAI.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "compare.py"


def load_compare_module() -> ModuleType:
    """Cargar ``scripts/compare.py`` como módulo, pese a no estar dentro del paquete ``app``.

    :returns: El módulo ``compare`` ya ejecutado.
    """
    spec = importlib.util.spec_from_file_location("compare_script", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


compare = load_compare_module()


class FakeEmbedder:
    """Doble de ``OpenAIEmbedder``: el texto que empieza por ``A`` apunta al eje x y el resto a 45 grados."""

    def embed_one(self, text: str) -> list[float]:
        """Devolver un vector fijo según el prefijo del texto.

        :param text: Texto a vectorizar.
        :returns: ``[1.0, 0.0]`` si el texto empieza por ``A``; ``[1.0, 1.0]`` en otro caso.
        """
        return [1.0, 0.0] if text.startswith("A") else [1.0, 1.0]


def test_identical_vectors_have_similarity_one() -> None:
    """Dos vectores iguales tienen similitud 1."""
    assert compare.cosine_similarity([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == pytest.approx(1.0)


def test_orthogonal_vectors_have_similarity_zero() -> None:
    """Dos vectores perpendiculares tienen similitud 0."""
    assert compare.cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)


def test_opposite_vectors_have_similarity_minus_one() -> None:
    """Dos vectores en sentido contrario tienen similitud -1."""
    assert compare.cosine_similarity([1.0, 2.0], [-1.0, -2.0]) == pytest.approx(-1.0)


def test_similarity_is_invariant_to_scaling() -> None:
    """Multiplicar un vector por un escalar no cambia la similitud coseno."""
    assert compare.cosine_similarity([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]) == pytest.approx(1.0)


def test_known_value_for_45_degrees() -> None:
    """El ángulo de 45 grados da 1/raíz(2), aproximadamente 0.70710678."""
    assert compare.cosine_similarity([1.0, 0.0], [1.0, 1.0]) == pytest.approx(0.70710678)


def test_mismatched_dimensions_raise_value_error() -> None:
    """Vectores de dimensiones distintas no se pueden comparar."""
    with pytest.raises(ValueError, match="dimension mismatch"):
        compare.cosine_similarity([1.0, 2.0], [1.0, 2.0, 3.0])


def test_zero_vector_raises_value_error() -> None:
    """La similitud con el vector cero no está definida y debe fallar explícitamente."""
    with pytest.raises(ValueError, match="zero vector"):
        compare.cosine_similarity([0.0, 0.0], [1.0, 1.0])


def test_empty_vectors_raise_value_error() -> None:
    """Dos vectores vacíos no tienen similitud definida."""
    with pytest.raises(ValueError, match="empty vectors"):
        compare.cosine_similarity([], [])


def test_main_prints_the_three_expected_lines(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """La salida tiene las líneas de texto A, texto B y similitud con cuatro decimales.

    :param monkeypatch: Fixture para sustituir el embedder por el doble.
    :param capsys: Fixture para capturar la salida por consola.
    """
    monkeypatch.setattr(compare, "OpenAIEmbedder", FakeEmbedder)

    exit_code = compare.main(["--text-a", "A: OAuth backend", "--text-b", "B: JWT service"])

    assert exit_code == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines == [
        "Text A: A: OAuth backend",
        "Text B: B: JWT service",
        "Cosine similarity: 0.7071",
    ]


def test_both_text_arguments_are_required() -> None:
    """Sin ``--text-b`` el parser termina con error de uso."""
    with pytest.raises(SystemExit):
        compare.parse_args(["--text-a", "solo uno"])
