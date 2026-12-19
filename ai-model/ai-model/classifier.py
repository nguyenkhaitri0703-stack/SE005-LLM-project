"""Phần "bộ não" của app: chuẩn bị ảnh, gọi model qua Ollama, chuẩn hóa câu trả lời.

Chỗ khác (backend, giao diện Gradio...) chỉ cần: from classifier import classify
    label, raw, request = classify("duong/dan/anh.jpg")
"""
import base64
import io
import os
import re
from pathlib import Path

import requests
from PIL import Image, ImageOps

# Đổi bằng biến môi trường, không cần sửa code (trong Docker: OLLAMA_URL=http://ollama:11434)
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
MODEL = os.getenv("MODEL", "qwen3-vl:2b-instruct")
PROMPT_FILE = Path(__file__).parent / "prompt.txt"
LABELS = ("PAPER", "PLASTIC", "METAL", "ORGANIC", "NOT_WASTE", "UNKNOWN")


def encode_image(path, max_size=1024):
    """Mở ảnh, xoay đúng chiều, nền trong suốt -> trắng, thu nhỏ, trả về base64 (JPEG)."""
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        img = img.convert("RGBA")
        white = Image.new("RGBA", img.size, "white")
        img = Image.alpha_composite(white, img).convert("RGB")
        img.thumbnail((max_size, max_size))
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=90)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def normalize_label(raw):
    """Câu trả lời thô -> một trong LABELS, hoặc INVALID nếu model nói linh tinh."""
    text = re.sub(r"<think>.*?</think>", " ", raw, flags=re.DOTALL)
    cleaned = re.sub(r"[^A-Z]+", "_", text.upper()).strip("_")
    return cleaned if cleaned in LABELS else "INVALID"


def build_request(image_base64):
    return {"model": MODEL, "messages": [
        {"role": "system", "content": PROMPT_FILE.read_text(encoding="utf-8").strip()},
        {"role": "user", "content": "Classify the item in this photo.", "images": [image_base64]}],
        "stream": False, "options": {"temperature": 0, "num_predict": 10}}


def classify(path):
    """Trả về (nhãn đã chuẩn hóa, câu trả lời thô, request đã rút gọn ảnh để hiển thị/log).

    Lỗi (Ollama tắt, chưa có model, quá lâu...) -> RuntimeError với thông báo dễ hiểu.
    """
    try:
        image = encode_image(path)
    except OSError as error:  # file thiếu, hỏng, hoặc không phải ảnh (Pillow ném lỗi riêng, không phải RuntimeError)
        raise RuntimeError("Cannot read this file as an image.") from error
    request = build_request(image)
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
    size = len(request["messages"][1]["images"][0])
    request["messages"][1]["images"] = [f"<base64 image, {size} characters>"]
    return normalize_label(raw), raw, request
