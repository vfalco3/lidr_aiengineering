#!/usr/bin/env bash
# Arranque de la Sesión 08 en Linux y macOS. La lógica está en arrancar.py.
cd "$(dirname "$0")" || exit 1
uv run python arrancar.py
status=$?
echo
echo "Código de salida: $status"
exit "$status"
