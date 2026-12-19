"""Phần "bộ não" của app: chuẩn bị ảnh, gọi model qua Ollama, chuẩn hóa câu trả lời."""
import base64
import io
import os
import re
from pathlib import Path

import requests
from PIL import Image, ImageOps

# Đọc từ biến môi trường để cùng một code chạy được cả ngoài và trong Docker
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
MODEL = os.getenv("MODEL", "qwen3-vl:2b-instruct")
PROMPT_FILE = Path(__file__).parent / "prompt.txt"
LABELS = ("PAPER", "PLASTIC", "METAL", "ORGANIC", "NOT_WASTE", "UNKNOWN")


def encode_image(path, max_size=1024):
    """Xoay đúng chiều, thu nhỏ rồi đổi ảnh thành chuỗi base64 để gửi qua JSON."""
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)  # ảnh điện thoại hay bị xoay ngang
        img = img.convert("RGBA")
        white = Image.new("RGBA", img.size, "white")  # nền trong suốt thành trắng
        img = Image.alpha_composite(white, img).convert("RGB")
        img.thumbnail((max_size, max_size))  # ảnh nhỏ hơn thì model chạy nhanh hơn
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=90)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def normalize_label(raw):
    """Đổi câu trả lời thô thành một nhãn. Không rõ đúng một nhãn thì là INVALID."""
    text = re.sub(r"<think>.*?</think>", " ", raw, flags=re.DOTALL)
    cleaned = re.sub(r"[^A-Z]+", "_", text.upper()).strip("_")
    return cleaned if cleaned in LABELS else "INVALID"


def build_request(image_base64):
    """Tạo nội dung gửi cho model: prompt hệ thống + câu hỏi kèm ảnh."""
    return {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": PROMPT_FILE.read_text(encoding="utf-8").strip()},
            {"role": "user", "content": "Classify the item in this photo.", "images": [image_base64]},
        ],
        "stream": False,
        "options": {"temperature": 0, "num_predict": 10},
    }


def classify(path):
    """Trả về (nhãn, câu trả lời thô, request đã gửi)."""
    request = build_request(encode_image(path))
    try:
        response = requests.post(f"{OLLAMA_URL}/api/chat", json=request, timeout=300)
    except requests.ConnectionError as error:
        raise RuntimeError(f"Cannot reach Ollama at {OLLAMA_URL}. Is it running?") from error
    except requests.Timeout as error:
        raise RuntimeError("Ollama took too long to answer. Please try again.") from error
    if response.status_code == 404:
        raise RuntimeError(f"Model {MODEL} is not downloaded. Run: ollama pull {MODEL}")
    if not response.ok:
        raise RuntimeError(f"Ollama error {response.status_code}: {response.text[:300]}")
    raw = response.json()["message"]["content"]

    # Bản để hiển thị: thay chuỗi ảnh rất dài bằng mô tả ngắn
    size = len(request["messages"][1]["images"][0])
    request["messages"][1]["images"] = [f"<base64 image, {size} characters>"]
    return normalize_label(raw), raw, request
