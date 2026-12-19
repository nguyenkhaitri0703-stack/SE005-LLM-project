"""Chạy thử model.
    python smoke_test.py                 -> đọc tests/cases.csv (cột: image,expected; đường dẫn ảnh tính từ tests/)
    python smoke_test.py a.jpg b.png     -> chỉ in nhãn của các ảnh đó
Kết quả ghi vào results/last_run.csv. Thoát mã 1 nếu có ảnh sai/thiếu."""
import csv
import sys
import time
from pathlib import Path

from classifier import classify

HERE = Path(__file__).resolve().parent  # chạy từ thư mục nào cũng tìm đúng tests/ và results/
TESTS, RESULTS = HERE / "tests", HERE / "results"


def load_cases():
    if len(sys.argv) > 1:
        return [(Path(p), "") for p in sys.argv[1:]]
    with open(TESTS / "cases.csv", encoding="utf-8") as f:
        lines = [line for line in f if line.strip() and not line.startswith("#")]
    return [(TESTS / r["image"], r["expected"].strip()) for r in csv.DictReader(lines)]


def main():
    cases = load_cases()
    if not cases:
        print("Chưa có ảnh nào: thêm dòng 'images/ten_anh.jpg,PAPER' vào tests/cases.csv (ảnh để trong tests/images/).")
        return
    rows, bad = [], 0
    for path, expected in cases:
        if not path.exists():
            label, secs, status = "-", 0.0, "THIẾU ẢNH"
        else:
            start = time.time()
            try:
                label = classify(path)[0]
            except RuntimeError as e:  # Ollama tắt / chưa có model: dừng luôn, chạy tiếp cũng vô ích
                sys.exit(f"LỖI: {e}")
            secs = time.time() - start
            status = "OK" if not expected or label == expected else "SAI"
        bad += status != "OK"
        rows.append([path.name, expected, label, f"{secs:.1f}", status])
        print(f"{status:10} {path.name:30} đoán={label:10} đúng={expected or '?':10} {secs:.1f}s")
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "last_run.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["image", "expected", "predicted", "seconds", "status"], *rows])
    print(f"{len(rows) - bad}/{len(rows)} đạt")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
