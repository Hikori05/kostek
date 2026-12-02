#!/usr/bin/env bash
# Linux / macOS: buduje samodzielny plik wykonywalny Kostek (bez instalacji Pythona)
# i pakuje go do archiwum gotowego do wysłania.
# Użycie: bash build.sh
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -x .venv/bin/python ]; then
  echo ">> Brak .venv – uruchamiam setup.sh"
  bash setup.sh
fi

if ! .venv/bin/python -c "import PyInstaller" >/dev/null 2>&1; then
  echo ">> Instaluję PyInstaller"
  .venv/bin/python -m pip install --disable-pip-version-check pyinstaller
fi

echo ">> Buduję wersję wykonywalną (PyInstaller)"
.venv/bin/pyinstaller kostek.spec --noconfirm

OS="$(uname -s)"
if [ "$OS" = "Darwin" ]; then
  ARCHIVE="dist/Kostek-macos.zip"
  rm -f "$ARCHIVE"
  (cd dist && zip -rq "Kostek-macos.zip" Kostek)
else
  ARCHIVE="dist/Kostek-linux.tar.gz"
  rm -f "$ARCHIVE"
  tar -czf "$ARCHIVE" -C dist Kostek
fi

echo
echo "Gotowe!"
echo "  Plik wykonywalny: demo/dist/Kostek/Kostek"
echo "  Gotowa paczka:    demo/$ARCHIVE"
