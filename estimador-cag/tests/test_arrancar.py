"""Tests de las funciones puras de ``arrancar.py``.

No ejecutan Docker, uv ni la API: el arranque completo se prueba a mano en cada sistema.
"""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path
from types import ModuleType

import pytest

ARRANCAR_PATH = Path(__file__).resolve().parents[1] / "arrancar.py"


def load_arrancar() -> ModuleType:
    """Cargar ``arrancar.py`` como módulo, sin ejecutar ``main``.

    :returns: El módulo ya cargado.
    """
    spec = importlib.util.spec_from_file_location("arrancar_script", ARRANCAR_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


arrancar = load_arrancar()


@pytest.mark.parametrize(
    "env_text",
    ["OPENAI_API_KEY=sk-abc\n", "OPENAI_API_KEY=\"sk-abc\"\n", "X=1\r\nOPENAI_API_KEY=sk-1\r\n", "OPENAI_API_KEY='sk-x'\n"],
    ids=["plain", "double_quoted", "crlf_after_other_var", "single_quoted"],
)
def test_has_openai_key_accepts_a_real_value(env_text: str) -> None:
    """Una clave con valor real se reconoce, con o sin comillas y con finales de línea CRLF.

    :param env_text: Contenido de ``.env`` de prueba.
    """
    assert arrancar.has_openai_key(env_text) is True


@pytest.mark.parametrize(
    "env_text",
    ["OPENAI_API_KEY=\n", "OPENAI_API_KEY=\r\n", "ANTHROPIC_API_KEY=sk-ant\n", "", "# OPENAI_API_KEY=sk-x\n"],
    ids=["empty", "empty_crlf", "only_anthropic", "empty_file", "commented"],
)
def test_has_openai_key_rejects_missing_or_empty_value(env_text: str) -> None:
    """Sin valor, sin línea o solo con la clave de Anthropic, la comprobación falla.

    :param env_text: Contenido de ``.env`` de prueba.
    """
    assert arrancar.has_openai_key(env_text) is False


def test_pytest_command_runs_every_session_test_file_verbosely() -> None:
    """El comando de tests incluye los ficheros de la sesión, incluido el de integración, y usa ``-v``."""
    command = arrancar.pytest_command()

    assert command[:3] == ["uv", "run", "pytest"]
    assert "tests/test_embedding_integration.py" in command
    assert "tests/test_ingest_sample.py" in command
    assert command[-1] == "-v"


def test_api_popen_kwargs_opens_a_new_console_on_windows() -> None:
    """En Windows la API se abre en una consola nueva y no necesita archivo de log."""
    kwargs = arrancar.api_popen_kwargs("nt", None)

    assert kwargs == {"creationflags": 0x00000010}
    assert kwargs["creationflags"] == subprocess.CREATE_NEW_CONSOLE


def test_api_popen_kwargs_detaches_and_logs_on_posix(tmp_path: Path) -> None:
    """En Linux y macOS la API corre en su propia sesión y su salida va al log.

    :param tmp_path: Directorio temporal para el archivo de log.
    """
    log = (tmp_path / "api.log").open("w", encoding="utf-8")
    try:
        kwargs = arrancar.api_popen_kwargs("posix", log)
    finally:
        log.close()

    assert kwargs["start_new_session"] is True
    assert kwargs["stdout"] is log
    assert kwargs["stderr"] == subprocess.STDOUT


def test_step_reports_failure_and_returns_false(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """Un paso obligatorio que devuelve código distinto de 0 se marca como fallido y muestra el motivo.

    :param monkeypatch: Fixture para sustituir la ejecución real.
    :param capsys: Fixture para leer la salida por consola.
    """
    monkeypatch.setattr(arrancar, "run", lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 1))

    assert arrancar.step(["uv", "sync"], "uv sync ha fallado.") is False
    assert "ERROR: uv sync ha fallado." in capsys.readouterr().out
