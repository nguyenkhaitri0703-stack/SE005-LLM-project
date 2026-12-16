"""Chạy mọi ảnh trong tests/cases.csv và lưu kết quả thật vào results/results.csv."""
import csv
import time
from pathlib import Path

from classifier import MODEL, classify

ROOT = Path(__file__).parent


def main():
    with open(ROOT / "tests" / "cases.csv", encoding="utf-8-sig", newline="") as file:
        cases = list(csv.DictReader(file))

    rows = []
    for case in cases:
        path = ROOT / "tests" / "images" / case["image"]
        start = time.time()
        if not path.exists():
            actual, raw = "MISSING_FILE", ""
        else:
            try:
                actual, raw, _ = classify(path)
            except (RuntimeError, OSError) as error:
                actual, raw = "ERROR", str(error)
        rows.append({
            "image": case["image"],
            "expected": case["expected"],
            "actual": actual,
            "match": "yes" if actual == case["expected"] else "no",
            "seconds": f"{time.time() - start:.1f}",
            "raw_output": raw,
            "model": MODEL,
        })
        print(f"{case['image']:20} expected={case['expected']:10} actual={actual:12} {rows[-1]['seconds']}s")

    if not rows:
        print("tests/cases.csv has no cases.")
        return
    output = ROOT / "results" / "results.csv"
    output.parent.mkdir(exist_ok=True)
    with open(output, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    correct = sum(row["match"] == "yes" for row in rows)
    print(f"\nMatched {correct}/{len(rows)}. Saved to {output}")


if __name__ == "__main__":
    main()
