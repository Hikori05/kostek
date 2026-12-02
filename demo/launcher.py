"""Punkt startowy dla zbudowanej wersji wykonywalnej Kostek AI (Windows / Linux / macOS).

Uruchamia lokalny serwer FastAPI/Uvicorn i automatycznie otwiera przeglądarkę.
"""
import os
import threading
import time
import webbrowser

import uvicorn

from app import app


def _open_browser(url: str):
    time.sleep(1.2)
    try:
        webbrowser.open(url)
    except Exception:
        pass


def main():
    host = os.environ.get("APP_HOST", "127.0.0.1")
    port = int(os.environ.get("APP_PORT", "8000"))
    url = f"http://{host}:{port}"

    print(f"Kostek AI uruchamia się pod adresem: {url}")
    print("Aby zatrzymać aplikację, zamknij to okno lub naciśnij Ctrl+C.")

    if os.environ.get("KOSTEK_NO_BROWSER", "0") != "1":
        threading.Thread(target=_open_browser, args=(url,), daemon=True).start()

    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
