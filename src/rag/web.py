"""Local TerraVue presentation server with a citation-ready RAG endpoint."""

from __future__ import annotations

import json
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from src.rag.answer import answer
from src.rag.llm import LocalModelUnavailable, generate_answer
from src.rag.search import INDEX, ROOT

ALLOWED_DIRS = ("presentation", "results", "data/external/maroc50/tiles", "data/raw/eurosat")
ALLOWED_FILES = {"TerraVue.html"}
ALLOWED_SUFFIXES = {".js", ".css", ".png", ".jpg", ".jpeg", ".csv", ".zip"}


class TerraVueHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def _json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlsplit(self.path)
        if parsed.path == "/api/rag/search":
            params = parse_qs(parsed.query)
            question = params.get("q", [""])[0].strip()
            if not question or len(question) > 500:
                self._json(400, {"error": "Saisissez une question de 1 à 500 caractères."})
                return
            if not INDEX.is_file():
                self._json(503, {"error": "Index documentaire absent. Lancez python -m src.rag.search build."})
                return
            try:
                result = answer(question)
            except (OSError, ValueError) as exc:
                self._json(500, {"error": f"Recherche indisponible : {exc}"})
                return
            self._json(200, {**result, "message": "" if result["passages"] else result["answer"]})
            return

        relative = unquote(parsed.path).lstrip("/") or "TerraVue.html"
        path = (ROOT / relative).resolve()
        allowed = path == ROOT / "TerraVue.html" or (
            path.suffix.lower() in ALLOWED_SUFFIXES
            and any(path.is_relative_to(ROOT / folder) for folder in ALLOWED_DIRS)
        )
        if not allowed or not path.is_file():
            self.send_error(404, "Fichier introuvable")
            return
        self.path = "/" + relative
        super().do_GET()

    def do_POST(self) -> None:
        if urlsplit(self.path).path != "/api/rag/answer":
            self.send_error(404, "Ressource introuvable")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 1 or length > 4096:
                raise ValueError("Taille de requête invalide.")
            payload = json.loads(self.rfile.read(length))
            question = payload["question"].strip()
            if not question or len(question) > 500:
                raise ValueError("Saisissez une question de 1 à 500 caractères.")
        except (ValueError, KeyError, TypeError, AttributeError):
            self._json(400, {"error": "Saisissez une question de 1 à 500 caractères."})
            return
        if not INDEX.is_file():
            self._json(503, {"error": "Index documentaire absent."})
            return
        try:
            result = generate_answer(question)
        except LocalModelUnavailable as exc:
            self._json(503, {"error": str(exc)})
            return
        self._json(200, result)


def serve(host: str = "127.0.0.1", port: int = 8765) -> None:
    with ThreadingHTTPServer((host, port), TerraVueHandler) as server:
        print(f"TerraVue disponible sur http://{host}:{port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    serve()
