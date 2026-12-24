"""Gom ảnh từ các bộ dữ liệu về 6 nhãn của nhóm. File này chỉ cần Pillow, không cần PyTorch.

Thư mục dữ liệu (đặt ở ổ D, bên trong mỗi thư mục giữ nguyên như lúc giải nén):
    garbage/    Garbage Dataset (Kaggle, sumn2u/garbage-classification-v2)
    realwaste/  RealWaste (UCI)
    coco/       COCO: ảnh val2017 và annotations/instances_val2017.json
    my-photos/  ảnh test tự chụp, chia thư mục paper, plastic, metal, organic, not_waste, unknown
    web-photos/ ảnh test lấy trên internet, chia thư mục như trên
"""
import hashlib
import json
import random
from collections import Counter, namedtuple
from concurrent.futures import ThreadPoolExecutor

from PIL import Image, ImageOps

LABELS = ["paper", "plastic", "metal", "organic", "not_waste", "unknown"]

# Tên thư mục trong bộ dữ liệu -> nhãn. "trash" và "Miscellaneous Trash" bị bỏ vì lẫn nhiều chất liệu.
FOLDERS = {
    "paper": "paper", "cardboard": "paper",
    "plastic": "plastic",
    "metal": "metal",
    "biological": "organic", "food organics": "organic", "vegetation": "organic",
    "glass": "unknown", "battery": "unknown", "clothes": "unknown", "shoes": "unknown", "textile trash": "unknown",
}

# Vật trong COCO chắc chắn không phải rác. Không lấy chai, cốc, sách, đồ ăn vì dễ lẫn với rác thật.
NOT_WASTE = {
    "person", "bicycle", "car", "motorcycle", "bus", "truck", "bench", "bird", "cat", "dog", "chair", "couch",
    "potted plant", "bed", "dining table", "tv", "laptop", "mouse", "keyboard", "cell phone", "sink",
    "refrigerator", "backpack", "umbrella", "traffic light", "fire hydrant",
}
NOT_WASTE_PER_CLASS = 90
IMAGES = {".jpg", ".jpeg", ".png", ".webp"}
GRAY = (114, 114, 114)  # màu viền giống trang web

Sample = namedtuple("Sample", "path box label")


def from_folders(root):
    """Ảnh trong thư mục có tên nằm trong FOLDERS, bỏ ảnh trùng hệt nhau."""
    samples, seen = [], set()
    for path in sorted(root.rglob("*")):
        label = FOLDERS.get(path.parent.name.lower())
        # Garbage Dataset có thể kèm bản thu nhỏ của chính các ảnh đó
        resized = any(part.lower().startswith("standardized") for part in path.parts)
        if not label or resized or path.suffix.lower() not in IMAGES:
            continue
        digest = hashlib.md5(path.read_bytes()).digest()
        if digest not in seen:
            seen.add(digest)
            samples.append(Sample(path, None, LABELS.index(label)))
    return samples


def from_coco(root):
    """Cắt từng vật không phải rác trong COCO, vì model cũng chỉ thấy phần ảnh nằm trong khung."""
    notes = next(root.rglob("instances_val2017.json"), None)
    if not notes:
        return []
    data = json.loads(notes.read_text(encoding="utf-8"))
    files = {p.name: p for p in root.rglob("*.jpg")}
    names = {c["id"]: c["name"] for c in data["categories"]}
    images = {i["id"]: i["file_name"] for i in data["images"]}
    by_class = {}
    for note in data["annotations"]:
        name, (x, y, w, h) = names[note["category_id"]], note["bbox"]
        path = files.get(images[note["image_id"]])
        if name in NOT_WASTE and path and min(w, h) >= 80 and not note["iscrowd"]:
            by_class.setdefault(name, []).append(Sample(path, (x, y, x + w, y + h), LABELS.index("not_waste")))
    pick = random.Random(0)
    return [s for _, group in sorted(by_class.items())
            for s in pick.sample(group, min(len(group), NOT_WASTE_PER_CLASS))]


def test_photos(root):
    return [Sample(p, None, i) for i, label in enumerate(LABELS)
            for p in sorted((root / label).glob("*")) if p.suffix.lower() in IMAGES]


def fingerprint(path):
    """256 bit mô tả ảnh nhìn ra sao, gần như không đổi khi ảnh bị đổi cỡ hay nén lại (dHash)."""
    with Image.open(path) as image:
        image.draft("L", (256, 256))
        small = ImageOps.exif_transpose(image).convert("L").resize((17, 16), Image.Resampling.BOX)
    p = small.tobytes()
    # +2 để nhiễu nén trên nền trơn không làm đổi bit
    return sum((p[17 * y + x] > p[17 * y + x + 1] + 2) << (16 * y + x) for y in range(16) for x in range(16))


def drop_lookalikes(samples, photos):
    """Bỏ khỏi phần dạy những ảnh trông giống ảnh test, để điểm test không bị cao giả."""
    with ThreadPoolExecutor(8) as pool:
        exam = set(pool.map(fingerprint, [s.path for s in photos]))
        looks = pool.map(fingerprint, [s.path for s in samples])
        return [s for s, look in zip(samples, looks, strict=True)
                if all((look ^ other).bit_count() > 8 for other in exam)]


def split(samples, part=0.15):
    """Chia train/validation, giữ tỉ lệ nhãn. Các vật cắt từ cùng một ảnh luôn nằm cùng một bên."""
    train, val = [], []
    for label in range(len(LABELS)):
        paths = sorted({s.path for s in samples if s.label == label})
        random.Random(0).shuffle(paths)
        held = set(paths[:round(len(paths) * part)])
        for s in samples:
            if s.label == label:
                (val if s.path in held else train).append(s)
    return train, val


def load_square(sample):
    """Mở ảnh, xoay đúng chiều, cắt hình vuông quanh vật kèm 10% viền, giống cách trang web cắt."""
    image = ImageOps.exif_transpose(Image.open(sample.path)).convert("RGB")
    x1, y1, x2, y2 = sample.box or (0, 0, *image.size)
    side = max(x2 - x1, y2 - y1) * (1.1 if sample.box else 1)
    left, top, side = round((x1 + x2 - side) / 2), round((y1 + y2 - side) / 2), round(side)
    square = Image.new("RGB", (side, side), GRAY)
    square.paste(image, (-left, -top))
    return square


def count(samples):
    found = Counter(s.label for s in samples)
    return {label: found[i] for i, label in enumerate(LABELS)}
