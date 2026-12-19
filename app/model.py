import sys
import tempfile
from pathlib import Path

# classifier.py của phần AI nằm ở ai-model/ai-model/ (tên thư mục có dấu "-" nên không import thẳng được)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ai-model" / "ai-model"))
import classifier  # noqa: E402


def classify_waste(image_bytes: bytes) -> str:
    """Phân loại rác từ một tấm ảnh bằng model qwen3-vl qua Ollama.

    Trả về một trong: "paper", "plastic", "metal", "organic", "not_waste", "unknown".
    Lỗi Ollama (tắt, chưa có model, quá giờ) hoặc model trả linh tinh -> RuntimeError.
    """
    # classifier.classify nhận đường dẫn file, nên ghi ảnh ra file tạm
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "upload"
        path.write_bytes(image_bytes)
        label = classifier.classify(path)[0]
    if label == "INVALID":
        raise RuntimeError("Model returned an unrecognised answer. Please try again.")
    return label.lower()
