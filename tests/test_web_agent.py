"""Exercise the local agent route and protect blind Morocco predictions."""

import json
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from src.rag import web


@pytest.fixture
def server(tmp_path, monkeypatch):
    (tmp_path / "TerraVue.html").write_text("TerraVue", encoding="utf-8")
    (tmp_path / "results" / "maroc50").mkdir(parents=True)
    (tmp_path / "results" / "maroc50" / "predictions_reservees.csv").write_text(
        "blind", encoding="utf-8")
    (tmp_path / "results" / "rapport.pdf").write_bytes(b"%PDF-1.4\n")
    (tmp_path / "data" / "nlp" / "extraction").mkdir(parents=True)
    (tmp_path / "data" / "nlp" / "extraction" / "train.jsonl").write_text(
        '{"id":"train_001"}\n', encoding="utf-8")
    (tmp_path / "results" / "nlp").mkdir(parents=True)
    (tmp_path / "results" / "nlp" / "lora_training.json").write_text(
        '{"status":"trained"}\n', encoding="utf-8")

    class FakeAgent:
        def handle(self, message, session_id):
            return {"reponse": message, "journal": [], "session": session_id}

        def delete_session(self, session_id):
            return session_id == "test_session"

    monkeypatch.setattr(web, "ROOT", tmp_path)
    monkeypatch.setattr(web, "AGENT", FakeAgent())
    httpd = web.ThreadingHTTPServer(("127.0.0.1", 0), web.TerraVueHandler)
    worker = Thread(target=httpd.serve_forever, daemon=True)
    worker.start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()
    httpd.server_close()
    worker.join(timeout=3)


def test_agent_route_and_session_deletion(server):
    body = json.dumps({"message": "Bonjour", "session_id": "test_session"}).encode()
    request = Request(server + "/api/agent/query", data=body,
                      headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(request, timeout=3) as reply:
        result = json.load(reply)
    assert result["reponse"] == "Bonjour"
    assert result["session"] == "test_session"

    request = Request(server + "/api/agent/session/test_session", method="DELETE")
    with urlopen(request, timeout=3) as reply:
        assert json.load(reply)["supprimee"] is True


def test_pdf_is_public_but_blind_predictions_are_not(server):
    with urlopen(server + "/results/rapport.pdf", timeout=3) as reply:
        assert reply.status == 200
    with pytest.raises(HTTPError) as error:
        urlopen(server + "/results/maroc50/predictions_reservees.csv", timeout=3)
    assert error.value.code == 404


def test_f5_export_is_public_without_opening_other_files(server):
    with urlopen(server + "/data/nlp/extraction/train.jsonl", timeout=3) as reply:
        assert json.loads(reply.readline())["id"] == "train_001"
    with pytest.raises(HTTPError) as error:
        urlopen(Request(server + "/data/nlp/extraction/train.jsonl", method="HEAD"), timeout=3)
    assert error.value.code == 405
    with urlopen(server + "/results/nlp/lora_training.json", timeout=3) as reply:
        assert json.load(reply)["status"] == "trained"


def test_correction_route_records_declared_review_without_touching_predictions(server, monkeypatch):
    seen = []

    def fake_record(payload):
        seen.append(payload)
        return {"id": "trace123", "statut": "correction_declaree_non_arbitree"}

    monkeypatch.setattr(web, "record_correction", fake_record)
    body = json.dumps({"site_id": "MA003", "date_label": "t1",
                       "classe_corrigee": "Forest", "auteur": "Lecteur",
                       "motif": "Contrôle visuel motivé."}).encode()
    request = Request(server + "/api/agent/correction", data=body,
                      headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(request, timeout=3) as reply:
        assert reply.status == 201
        assert json.load(reply)["statut"] == "correction_declaree_non_arbitree"
    assert seen[0]["site_id"] == "MA003"
