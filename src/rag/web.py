"""Local TerraVue presentation server with a citation-ready RAG endpoint."""

from __future__ import annotations

import json
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from src.agent.core import TerraVueAgent
from src.agent.corrections import record_correction
from src.nlp.lora_extractor import LoRAExtractor
from src.rag.answer import answer
from src.rag.llm import ModelUnavailable, generate_answer
from src.rag.search import INDEX, ROOT

ALLOWED_DIRS = ("presentation", "results", "data/external/maroc50/tiles", "data/raw/eurosat")
ALLOWED_FILES = {"TerraVue.html", "data/rag_nvidia_review.csv",
                 "data/rag_reference_assistant_triage.csv", "data/rag_final_questions.csv",
                 "data/nlp/extraction/train.jsonl", "data/nlp/extraction/validation.jsonl",
                 "data/nlp/extraction/test_manuel_modele.csv",
                 "results/nlp/extraction_baseline_validation.json",
                 "results/nlp/lora_training.json",
                 "results/nlp/extraction_comparison_validation.json"}
ALLOWED_SUFFIXES = {".js", ".css", ".png", ".jpg", ".jpeg", ".csv", ".zip", ".pdf"}
PRIVATE_RESULT_NAMES = {"predictions_reservees.csv"}
AGENT = TerraVueAgent(extractor=LoRAExtractor())


class TerraVueHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_HEAD(self) -> None:
        self.send_error(405, "Méthode non disponible")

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
        allowed = relative in ALLOWED_FILES or (
            path.suffix.lower() in ALLOWED_SUFFIXES
            and any(path.is_relative_to(ROOT / folder) for folder in ALLOWED_DIRS)
        )
        if not allowed or path.name in PRIVATE_RESULT_NAMES or not path.is_file():
            self.send_error(404, "Fichier introuvable")
            return
        self.path = "/" + relative
        super().do_GET()

    def do_POST(self) -> None:
        route = urlsplit(self.path).path
        if route not in {"/api/rag/answer", "/api/agent/query", "/api/agent/correction"}:
            self.send_error(404, "Ressource introuvable")
            return
        if route == "/api/agent/correction":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 1 or length > 4096:
                    raise ValueError("Taille de requête invalide.")
                entry = record_correction(json.loads(self.rfile.read(length)))
            except (ValueError, KeyError, TypeError, UnicodeError, json.JSONDecodeError) as exc:
                self._json(400, {"error": str(exc) or "Correction invalide."})
                return
            except OSError:
                self._json(500, {"error": "Enregistrement local indisponible."})
                return
            self._json(201, entry)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 1 or length > 4096:
                raise ValueError("Taille de requête invalide.")
            payload = json.loads(self.rfile.read(length))
            question = payload["question" if route == "/api/rag/answer" else "message"].strip()
            if not question or len(question) > 500:
                raise ValueError("Saisissez une question de 1 à 500 caractères.")
        except (ValueError, KeyError, TypeError, AttributeError):
            self._json(400, {"error": "Saisissez une question de 1 à 500 caractères."})
            return
        if route == "/api/agent/query":
            try:
                result = AGENT.handle(question, payload.get("session_id", "default"))
            except ValueError as exc:
                self._json(400, {"error": str(exc)})
                return
            except (OSError, RuntimeError, KeyError) as exc:
                self._json(500, {"error": f"Analyse indisponible : {exc}"})
                return
            self._json(200, result)
            return
        if not INDEX.is_file():
            self._json(503, {"error": "Index documentaire absent."})
            return
        try:
            result = generate_answer(question)
        except ModelUnavailable as exc:
            self._json(503, {"error": str(exc)})
            return
        self._json(200, result)

    def do_DELETE(self) -> None:
        route = urlsplit(self.path).path
        prefix = "/api/agent/session/"
        if not route.startswith(prefix):
            self.send_error(404, "Ressource introuvable")
            return
        session_id = unquote(route[len(prefix):])
        if not session_id or len(session_id) > 64 or not all(
            char.isascii() and (char.isalnum() or char in "_-") for char in session_id
        ):
            self._json(400, {"error": "Identifiant de session invalide."})
            return
        self._json(200, {"supprimee": AGENT.delete_session(session_id)})


def serve(host: str = "127.0.0.1", port: int = 8765) -> None:
    with ThreadingHTTPServer((host, port), TerraVueHandler) as server:
        print(f"TerraVue disponible sur http://{host}:{port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    serve()
