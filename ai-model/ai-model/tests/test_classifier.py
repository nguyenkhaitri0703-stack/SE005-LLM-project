"""Test offline, không cần Ollama:  python tests/test_classifier.py"""
import base64
import io
import sys
import tempfile
from pathlib import Path
from unittest import mock

import requests
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import classifier as c


def fake(status=200, text="paper"):
    r = mock.Mock(status_code=status, ok=status < 400, text="boom")
    r.json.return_value = {"message": {"content": text}}
    return r


def raises(fragment, **patch):
    with mock.patch.object(c.requests, "post", **patch):
        try:
            c.classify(png)
        except RuntimeError as e:
            assert fragment in str(e), str(e)
            return
        raise AssertionError("expected RuntimeError")


# normalize_label
assert c.normalize_label("PAPER") == "PAPER"
assert c.normalize_label(" not waste.\n") == "NOT_WASTE"
assert c.normalize_label("<think>hmm metal?</think>PLASTIC") == "PLASTIC"
assert c.normalize_label("banana") == "INVALID"
assert c.normalize_label("") == "INVALID"

# prompt.txt phải nhắc đủ mọi nhãn mà code chấp nhận
prompt = c.PROMPT_FILE.read_text(encoding="utf-8")
assert all(label in prompt for label in c.LABELS)

# ảnh PNG trong suốt, to -> JPEG <= 1024, nền trắng
png = Path(tempfile.mkdtemp()) / "x.png"
Image.new("RGBA", (2000, 1000), (255, 0, 0, 0)).save(png)
img = Image.open(io.BytesIO(base64.b64decode(c.encode_image(png))))
assert img.format == "JPEG" and max(img.size) == 1024, (img.format, img.size)
assert min(img.getpixel((10, 10))) > 240

# request gửi cho Ollama
req = c.build_request("QUJD")
assert req["model"] == c.MODEL and req["stream"] is False
assert req["options"] == {"temperature": 0, "num_predict": 10}
assert req["messages"][0]["content"] == prompt.strip() and req["messages"][1]["images"] == ["QUJD"]

# classify: đường chạy đúng + các lỗi
with mock.patch.object(c.requests, "post", return_value=fake()) as post:
    label, raw, request = c.classify(png)
assert (label, raw) == ("PAPER", "paper")
assert request["messages"][1]["images"][0].startswith("<base64 image")
assert post.call_args.args[0] == f"{c.OLLAMA_URL}/api/chat"
raises("Cannot reach Ollama", side_effect=requests.ConnectionError)
raises("too long", side_effect=requests.Timeout)
raises("ollama pull", return_value=fake(404))
raises("Ollama error 500", return_value=fake(500))

# file không phải ảnh / không tồn tại -> RuntimeError, không để lỗi của Pillow lọt ra ngoài
txt = png.with_name("notes.txt")
txt.write_text("hello")
for bad in (txt, png.with_name("missing.png")):
    try:
        c.classify(bad)
    except RuntimeError as e:
        assert "as an image" in str(e), str(e)
    else:
        raise AssertionError("expected RuntimeError")

print("OK: tất cả test offline đều qua")
