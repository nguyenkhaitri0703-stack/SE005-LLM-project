import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import model
from app.app import app

client = TestClient(app)


def png_bytes():
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), "white").save(buffer, format="PNG")
    return buffer.getvalue()


def post_image():
    return client.post("/predict", files={"file": ("x.png", png_bytes(), "image/png")})


@pytest.mark.parametrize("raw,expected", [("METAL", "metal"), ("NOT_WASTE", "not_waste")])
def test_label_is_lowercase(monkeypatch, raw, expected):
    monkeypatch.setattr(model.classifier, "classify", lambda path: (raw, raw, {}))
    r = post_image()
    assert r.status_code == 200
    assert r.json() == {"label": expected}


def test_ollama_down_gives_readable_503(monkeypatch):
    def down(path):
        raise RuntimeError("Cannot reach Ollama at http://127.0.0.1:11434. Is it running?")

    monkeypatch.setattr(model.classifier, "classify", down)
    r = post_image()
    assert r.status_code == 503
    assert "Ollama" in r.json()["detail"]


def test_invalid_answer_gives_503(monkeypatch):
    monkeypatch.setattr(model.classifier, "classify", lambda path: ("INVALID", "banana", {}))
    assert post_image().status_code == 503
