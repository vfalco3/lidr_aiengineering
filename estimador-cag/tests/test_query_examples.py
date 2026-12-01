"""Tests de ``scripts/query_examples.py`` con un transporte HTTP falso.

No hace falta el servicio ni la base de datos: ``httpx.MockTransport`` responde a ``/search``.
"""

from __future__ import annotations

import importlib.util
import json
from functools import partial
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx
import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "query_examples.py"


def load_query_examples() -> ModuleType:
    """Cargar ``scripts/query_examples.py`` como módulo, fuera del paquete ``app``.

    :returns: El módulo ya ejecutado.
    """
    spec = importlib.util.spec_from_file_location("query_examples_script", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


qe = load_query_examples()


def fake_body(distance: float = 0.231, content: str = "Backend service implementation with JWT-based authentication...") -> dict[str, Any]:
    """Respuesta de ``POST /search`` con un único resultado de prueba.

    :param distance: Distancia coseno del resultado.
    :param content: Texto del chunk.
    :returns: Diccionario con la forma del contrato.
    """
    return {
        "query": "q",
        "k": 5,
        "search_time_ms": 12,
        "results": [
            {
                "chunk_id": 156,
                "document_id": 12,
                "chunk_type": "budget_component",
                "content": content,
                "distance": distance,
                "metadata": {},
            }
        ],
    }


def test_build_search_payload_carries_query_and_k() -> None:
    """El cuerpo de la petición lleva la consulta y ``k``, con 5 por defecto."""
    assert qe.build_search_payload("hola") == {"query": "hola", "k": 5}
    assert qe.build_search_payload("hola", k=3) == {"query": "hola", "k": 3}


def test_make_snippet_collapses_whitespace_into_one_line() -> None:
    """Saltos de línea y tabuladores se convierten en espacios simples."""
    assert qe.make_snippet("uno\n\n  dos\tTRES") == "uno dos TRES"


def test_make_snippet_truncates_long_text_to_120_characters() -> None:
    """Un texto de 200 caracteres se recorta a 120 y termina en puntos suspensivos."""
    snippet = qe.make_snippet("a" * 200)

    assert snippet == "a" * 120 + "..."


def test_make_snippet_keeps_short_text_untouched() -> None:
    """Un texto corto no se recorta ni se le añaden puntos suspensivos."""
    assert qe.make_snippet("texto corto") == "texto corto"


def test_format_block_prints_distance_with_four_decimals_and_chunk_fields() -> None:
    """Cada resultado muestra chunk_id, distancia con cuatro decimales, chunk_type y el fragmento."""
    block = qe.format_query_block("Sanity", "consulta", fake_body(distance=0.2310449))

    assert "== Sanity" in block
    assert "1. chunk_id=156  distance=0.2310  chunk_type=budget_component" in block
    assert "Backend service implementation with JWT-based authentication..." in block


def test_format_block_reports_when_there_are_no_results() -> None:
    """Sin resultados, el bloque lo dice explícitamente."""
    block = qe.format_query_block("Dominio distinto", "mobile app", {"search_time_ms": 3, "results": []})

    assert "(sin resultados)" in block


def test_run_examples_sends_the_five_queries_in_order_with_k_five() -> None:
    """Se envían exactamente las cinco consultas del enunciado, en orden, con k=5, a ``/search``."""
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/search"
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=fake_body())

    with httpx.Client(base_url="http://test", transport=httpx.MockTransport(handler)) as client:
        output = qe.run_examples(client)

    assert [payload["query"] for payload in seen] == [query for _, query in qe.EXAMPLE_QUERIES]
    assert len(qe.EXAMPLE_QUERIES) == 5
    assert all(payload["k"] == 5 for payload in seen)
    assert output.count("== ") == 5


def test_main_prints_the_blocks_and_returns_zero(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """Con el servicio respondiendo, ``main`` imprime los cinco bloques y devuelve 0.

    :param monkeypatch: Fixture para sustituir el transporte HTTP.
    :param capsys: Fixture para capturar la salida por consola.
    """
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=fake_body()))
    monkeypatch.setattr(qe.httpx, "Client", partial(httpx.Client, transport=transport))

    assert qe.main() == 0
    assert capsys.readouterr().out.count("== ") == 5


def test_main_returns_one_when_the_service_fails(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """Si ``/search`` responde 500, ``main`` devuelve 1 y explica el error por la salida de error.

    :param monkeypatch: Fixture para sustituir el transporte HTTP.
    :param capsys: Fixture para capturar la salida de error.
    """
    transport = httpx.MockTransport(lambda request: httpx.Response(500, json={"detail": "x"}))
    monkeypatch.setattr(qe.httpx, "Client", partial(httpx.Client, transport=transport))

    assert qe.main() == 1
    assert "Error al consultar" in capsys.readouterr().err


def test_main_uses_api_base_url_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """La variable ``API_BASE_URL`` decide el host al que se llama.

    :param monkeypatch: Fixture para fijar la variable de entorno y sustituir el transporte.
    """
    hosts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        hosts.append(request.url.host)
        return httpx.Response(200, json=fake_body())

    monkeypatch.setenv("API_BASE_URL", "http://api.test")
    monkeypatch.setattr(qe.httpx, "Client", partial(httpx.Client, transport=httpx.MockTransport(handler)))

    qe.main()

    assert set(hosts) == {"api.test"}


def test_main_prints_the_api_detail_when_search_is_unavailable(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """Si ``/search`` responde 503 con un ``detail``, ``main`` lo muestra por la salida de error.

    :param monkeypatch: Fixture para sustituir el transporte HTTP.
    :param capsys: Fixture para leer la salida de error.
    """
    transport = httpx.MockTransport(lambda request: httpx.Response(503, json={"detail": "Falta OPENAI_API_KEY en .env."}))
    monkeypatch.setattr(qe.httpx, "Client", partial(httpx.Client, transport=transport))

    assert qe.main() == 1
    assert "Falta OPENAI_API_KEY en .env." in capsys.readouterr().err
