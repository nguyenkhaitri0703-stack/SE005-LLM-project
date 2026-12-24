"""Train Model 1 (tìm vật): dạy thêm cho YOLO26n biết rác ngoài đường mà không quên đồ vật thường ngày.

    python ai-model/cnn/train_detector.py D:/waste-data --check     # chạy thử nhanh
    python ai-model/cnn/train_detector.py D:/waste-data

Chỉ có một lớp duy nhất là "vật". Chất liệu do Model 2 đọc.
Cần thêm trong D:/waste-data: taco/ (TACO.zip từ Zenodo) và coco/ đã dùng cho train.py.
"""
import argparse
import json
import os
import random
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import onnxruntime
from PIL import Image, ImageOps
from ultralytics import YOLO

SIZE = 416       # cỡ ảnh trang web dùng
MIN_SCORE = 0.35  # ngưỡng trang web dùng cho vật mới
TINY = 0.02      # khung nhỏ hơn 2% cạnh ảnh thì ở cỡ 416 không còn nhìn ra gì
COCO_IMAGES = 3000
HERE = Path(__file__).resolve().parent
WEB_MODEL = HERE.parent.parent / "static" / "model" / "yolo26n.onnx"


def read_notes(notes, root):
    """[(ảnh, (rộng, cao), [khung x1 y1 x2 y2])] từ file chú thích kiểu COCO, gộp mọi loại vật thành một."""
    data = json.loads(notes.read_text(encoding="utf-8"))
    boxes = {}
    for note in data["annotations"]:
        x, y, w, h = note["bbox"]
        if not note.get("iscrowd"):
            boxes.setdefault(note["image_id"], []).append((x, y, x + w, y + h))
    found = []
    for info in data["images"]:
        path, long = root / info["file_name"], max(info["width"], info["height"])
        kept = [b for b in boxes.get(info["id"], []) if min(b[2] - b[0], b[3] - b[1]) >= TINY * long]
        if kept and path.exists():
            found.append((path, (info["width"], info["height"]), kept))
    return found


def shrink(item, name, folder):
    """Lưu bản thu nhỏ kèm file nhãn kiểu YOLO. Trả (đường dẫn, khung theo tỉ lệ 0..1), hoặc None nếu ảnh hỏng."""
    path, size, boxes = item
    try:
        image = Image.open(path)
        # Khung được vẽ trên ảnh có cỡ ghi trong chú thích: có ảnh đã xoay theo EXIF, có ảnh chưa
        if image.size != size:
            image = ImageOps.exif_transpose(image)
        if image.size != size:
            return None
        image = image.convert("RGB")
        image.thumbnail((640, 640))
    except OSError:
        return None
    out = folder / "images" / f"{name}.jpg"
    image.save(out, quality=90, exif=b"")
    scaled = np.clip(np.array(boxes, float) / [*size, *size], 0, 1)
    lines = [f"0 {(a + c) / 2:.5f} {(b + d) / 2:.5f} {c - a:.5f} {d - b:.5f}" for a, b, c, d in scaled]
    (folder / "labels" / f"{name}.txt").write_text("\n".join(lines))
    return out, scaled


def prepare(data, folder, limit):
    taco_notes = [p for p in (data / "taco").rglob("annotations.json") if (p.parent / "batch_1").exists()]
    coco_notes = next((data / "coco").rglob("instances_val2017.json"), None)
    coco_root = next((data / "coco").rglob("val2017"), None)
    if not taco_notes:
        raise SystemExit(f"Không thấy TACO trong {data / 'taco'} (cần annotations.json nằm cạnh thư mục batch_1)")
    if not coco_notes or not coco_root:
        raise SystemExit(f"Không thấy COCO val2017 trong {data / 'coco'}")
    items = {"taco": read_notes(taco_notes[0], taco_notes[0].parent), "coco": read_notes(coco_notes, coco_root)}
    for sub in ("images", "labels"):
        (folder / sub).mkdir(parents=True, exist_ok=True)
    train, val = [], {}
    for source, found in items.items():
        random.Random(0).shuffle(found)
        found = found[:min(limit, COCO_IMAGES) if source == "coco" else limit]
        names = [f"{source}_{i}" for i in range(len(found))]
        with ThreadPoolExecutor(8) as pool:
            ready = [r for r in pool.map(shrink, found, names, [folder] * len(found)) if r]
        cut = round(len(ready) * 0.15)
        val[source] = ready[:cut]
        # Rác được xem hai lần mỗi vòng để không bị ảnh COCO lấn át
        train += [str(path) for path, _ in ready[cut:]] * (2 if source == "taco" else 1)
        print(f"{source}: {len(ready)} ảnh dùng được (bỏ {len(found) - len(ready)}), giữ {cut} ảnh để kiểm tra")
    (folder / "train.txt").write_text("\n".join(train), encoding="utf-8")
    (folder / "val.txt").write_text("\n".join(str(p) for found in val.values() for p, _ in found), encoding="utf-8")
    config = {"path": str(folder), "train": "train.txt", "val": "val.txt", "names": {"0": "item"}}
    (folder / "data.yaml").write_text(json.dumps(config), encoding="utf-8")  # JSON cũng là YAML hợp lệ
    return val


def export(weights, path):
    made = Path(YOLO(weights).export(format="onnx", dynamic=True, simplify=True, opset=17, end2end=False))
    shutil.move(made, path)
    return onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])


def overlap(a, b):
    """IoU của mọi cặp khung."""
    low, high = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    shared = np.clip(high - low, 0, None).prod(2)
    area = [(x[:, 2:] - x[:, :2]).prod(1) for x in (a, b)]
    return shared / (area[0][:, None] + area[1][None] - shared + 1e-9)


def find(session, path):
    """Khung theo tỉ lệ 0..1, xử lý y như static/ai.js và static/scan.js."""
    image = Image.open(path)
    scale = SIZE / max(image.size)
    new = round(image.width * scale), round(image.height * scale)
    dx, dy = (SIZE - new[0]) // 2, (SIZE - new[1]) // 2
    square = Image.new("RGB", (SIZE, SIZE), (114, 114, 114))
    square.paste(image.resize(new), (dx, dy))
    pixels = np.asarray(square, np.float32).transpose(2, 0, 1)[None] / 255
    out = session.run(None, {session.get_inputs()[0].name: pixels})[0][0]
    score = out[4:].max(0)
    out, score = out[:, score >= MIN_SCORE], score[score >= MIN_SCORE]
    cx, cy, w, h = out[:4]
    boxes = (np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1) - [dx, dy, dx, dy]) / [*new, *new]
    kept = []
    for i in np.argsort(-score):
        if not kept or overlap(boxes[[i]], boxes[kept]).max() < 0.5:
            kept.append(i)
    return np.clip(boxes[kept], 0, 1).reshape(-1, 4)


def judge(session, found):
    """(tỉ lệ vật được tìm thấy, số khung thừa trung bình mỗi ảnh)."""
    hit = total = extra = 0
    for path, truth in found:
        boxes = find(session, path)
        match = overlap(truth, boxes) >= 0.5 if len(boxes) else np.zeros((len(truth), 0), bool)
        hit, total, extra = hit + match.any(1).sum(), total + len(truth), extra + (~match.any(0)).sum()
    return hit / max(total, 1), extra / max(len(found), 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch", type=int, default=32, help="giảm còn 16 nếu báo hết bộ nhớ GPU")
    parser.add_argument("--check", action="store_true", help="chạy thử nhanh, không ghi đè model của trang web")
    args = parser.parse_args()
    data, folder = args.data.resolve(), args.data.resolve() / ("detector-check" if args.check else "detector")

    print("Đang chuẩn bị ảnh, có thể mất vài phút...", flush=True)
    val = prepare(data, folder, 60 if args.check else 10**9)
    os.chdir(folder)  # Ultralytics tải trọng số về thư mục hiện tại; đừng để rơi vào repo
    # workers=0 vì trên Windows mỗi tiến trình phụ nạp lại cả PyTorch và làm hết bộ nhớ ảo
    result = YOLO("yolo26n.pt").train(data=str(folder / "data.yaml"), imgsz=SIZE, epochs=1 if args.check else args.epochs,
                                      batch=args.batch, workers=0, cache="ram", patience=12, project=str(folder / "runs"),
                                      name="item", exist_ok=True, seed=0, plots=False)

    runs = HERE / "runs"
    runs.mkdir(exist_ok=True)
    sessions = {"cũ": export("yolo26n.pt", runs / "detector-old.onnx"),
                "mới": export(Path(result.save_dir) / "weights" / "best.pt", runs / "detector-new.onnx")}
    report = {name: {source: judge(session, found) for source, found in val.items()} for name, session in sessions.items()}
    print(f"\n{'model':<8}{'tìm thấy rác':>14}{'khung thừa/ảnh':>16}{'tìm thấy đồ vật':>18}{'khung thừa/ảnh':>16}")
    for name, r in report.items():
        print(f"{name:<8}{r['taco'][0]:>14.1%}{r['taco'][1]:>16.2f}{r['coco'][0]:>18.1%}{r['coco'][1]:>16.2f}")
    (runs / "detector-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")

    old, new = report["cũ"], report["mới"]
    # Tìm được nhiều rác hơn, không quên đồ vật, và không khoanh bừa
    better = (new["taco"][0] > old["taco"][0] and new["coco"][0] >= old["coco"][0] - 0.1
              and new["taco"][1] <= old["taco"][1] + 1)
    if args.check:
        print("Chạy thử xong, model của trang web giữ nguyên.")
    elif better:
        shutil.copy(runs / "detector-new.onnx", WEB_MODEL)
        print("Model mới tốt hơn, đã chép vào", WEB_MODEL)
    else:
        print("Model mới chưa tốt hơn (không tìm được thêm rác, quên đồ vật, hoặc khoanh thừa quá nhiều). Giữ model cũ.")


if __name__ == "__main__":
    main()
