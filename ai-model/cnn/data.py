"""Gom ảnh từ các bộ dữ liệu về 6 nhãn của nhóm. File này chỉ cần Pillow, không cần PyTorch.

Thư mục dữ liệu (đặt ở ổ D, bên trong mỗi thư mục giữ nguyên như lúc giải nén):
    garbage/    Garbage Dataset (Kaggle, sumn2u/garbage-classification-v2)
    realwaste/  RealWaste (UCI)
    coco/       COCO: ảnh val2017 và annotations/instances_val2017.json
    taco/       TACO: rác thật ngoài đường, có khoanh vùng và loại rác
    caltech/    Caltech-256 (không bắt buộc): đồ vật thường ngày chụp nền sạch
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
    "refrigerator", "backpack", "umbrella", "traffic light", "fire hydrant", "microwave", "oven", "toaster", "toilet",
    "handbag", "suitcase", "clock", "remote", "teddy bear", "hair drier", "skateboard", "stop sign", "parking meter",
}
NOT_WASTE_PER_CLASS = 200
PER_CALTECH_CLASS = 50
PER_FOLDER = {"clothes": 900, "shoes": 900}  # đừng để quần áo, giày lấn át thủy tinh trong nhãn unknown

# Loại rác của TACO -> chất liệu. Loại không ghi ở đây (thuốc lá, dây, rác không rõ...) thì bỏ.
TACO = {
    "paper": """Corrugated carton, Egg carton, Magazine paper, Normal paper, Other carton, Paper bag, Paper cup, Pizza box,
        Toilet tube, Wrapping paper, Drink carton, Meal carton, Tissues, Paper straw""",
    "plastic": """Clear plastic bottle, Crisp packet, Disposable food container, Disposable plastic cup, Foam cup,
        Foam food container, Garbage bag, Other plastic, Other plastic bottle, Other plastic container, Other plastic cup,
        Other plastic wrapper, Plastic bottle cap, Plastic film, Plastic lid, Plastic straw, Plastic utensils,
        Polypropylene bag, Single-use carrier bag, Six pack rings, Spread tub, Squeezable tube, Styrofoam piece,
        Tupperware, Plastic glooves""",
    "metal": "Aerosol, Aluminium foil, Drink can, Food Can, Metal bottle cap, Metal lid, Pop tab, Scrap metal",
    "organic": "Food waste",
    "unknown": "Broken glass, Glass bottle, Glass cup, Glass jar, Battery, Shoe",
}
TACO_LABEL = {" ".join(kind.split()): label for label, kinds in TACO.items() for kind in kinds.split(",")}

# Thư mục của Caltech-256 (dạng 003.backpack) là đồ đang dùng, không phải rác
CALTECH = {
    "backpack", "baseball-glove", "bathtub", "binoculars", "boom-box", "bulldozer", "calculator", "camcorder", "cd",
    "chandelier-101", "computer-keyboard", "computer-monitor", "computer-mouse", "car-side-101", "desk-globe", "doorknob",
    "electric-guitar-101", "eyeglasses", "faces-easy-101", "fire-extinguisher", "fire-truck", "flashlight", "grand-piano-101",
    "head-phones", "hot-tub", "ipod", "joy-stick", "ladder", "laptop-101", "lightbulb", "mailbox", "microscope", "microwave",
    "motorbikes-101", "mountain-bike", "people", "pci-card", "photocopier", "pram", "refrigerator", "school-bus", "screwdriver",
    "stained-glass", "steering-wheel", "teapot", "teddy-bear", "telephone-box", "tennis-racket", "toaster", "touring-bike",
    "treadmill", "tripod", "umbrella-101", "vcr", "video-projector", "washing-machine", "watch-101", "wheelbarrow", "yo-yo",
}
IMAGES = {".jpg", ".jpeg", ".png", ".webp"}
GRAY = (114, 114, 114)  # màu viền giống trang web

# size: cỡ ảnh mà box được đo trên đó, cần cho ảnh có thể đã xoay hoặc chưa xoay theo EXIF
Sample = namedtuple("Sample", "path box label size", defaults=[None])


def from_folders(root):
    """Ảnh trong thư mục có tên nằm trong FOLDERS, bỏ ảnh trùng hệt nhau."""
    samples, seen, taken = [], set(), Counter()
    for path in sorted(root.rglob("*")):
        folder = path.parent.name.lower()
        label = FOLDERS.get(folder)
        # Garbage Dataset có thể kèm bản thu nhỏ của chính các ảnh đó
        resized = any(part.lower().startswith("standardized") for part in path.parts)
        if not label or resized or path.suffix.lower() not in IMAGES:
            continue
        digest = hashlib.md5(path.read_bytes()).digest()
        if digest not in seen:
            seen.add(digest)
            taken[folder] += 1
            if taken[folder] <= PER_FOLDER.get(folder, 10**9):
                samples.append(Sample(path, None, LABELS.index(label)))
    return samples


def from_caltech(root):
    folders = sorted(d for d in root.rglob("*.*") if d.is_dir() and d.name.partition(".")[2] in CALTECH)
    return [Sample(p, None, LABELS.index("not_waste")) for d in folders for p in sorted(d.glob("*.jpg"))[:PER_CALTECH_CLASS]]


def from_taco(root):
    """(phần dạy, phần test) gồm từng vật rác, cộng các mảng nền không có rác làm nhãn not_waste."""
    notes = next((p for p in root.rglob("annotations.json") if (p.parent / "batch_1").exists()), None)
    if not notes:
        return [], []
    data = json.loads(notes.read_text(encoding="utf-8"))
    names = {c["id"]: c["name"] for c in data["categories"]}
    things = {}
    for note in data["annotations"]:
        x, y, w, h = note["bbox"]
        things.setdefault(note["image_id"], []).append((names[note["category_id"]], (x, y, x + w, y + h)))
    pick, parts = random.Random(0), ([], [])
    for info in sorted(data["images"], key=lambda i: i["id"]):
        part = parts[pick.random() < 0.2]  # cả ảnh nằm hẳn một bên
        path, size = notes.parent / info["file_name"], (info["width"], info["height"])
        if not path.exists():
            continue
        found = things.get(info["id"], [])
        for name, box in found:
            if name in TACO_LABEL and max(box[2] - box[0], box[3] - box[1]) >= 100:
                part.append(Sample(path, box, LABELS.index(TACO_LABEL[name]), size))
        for _ in range(10):
            side = pick.uniform(0.25, 0.5) * min(size)
            x, y = pick.uniform(0, size[0] - side), pick.uniform(0, size[1] - side)
            if all(b[0] >= x + side or b[2] <= x or b[1] >= y + side or b[3] <= y for _, b in found):
                part.append(Sample(path, (x, y, x + side, y + side), LABELS.index("not_waste"), size))
                break
    return parts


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


def drop_copies(photos, roots):
    """Bỏ ảnh test là bản chép từ chính bộ dữ liệu dạy (kể cả bản thu nhỏ), vì chúng không đo được rác thật."""
    paths = [p for root in roots for p in root.rglob("*") if p.suffix.lower() in IMAGES]
    with ThreadPoolExecutor(8) as pool:
        known = set(pool.map(fingerprint, paths))
        looks = pool.map(fingerprint, [s.path for s in photos])
        return [s for s, look in zip(photos, looks, strict=True)
                if all((look ^ other).bit_count() > 8 for other in known)]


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
    image = Image.open(sample.path)
    if image.size != sample.size:
        image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")
    x1, y1, x2, y2 = sample.box or (0, 0, *image.size)
    side = max(x2 - x1, y2 - y1) * (1.1 if sample.box else 1)
    left, top, side = round((x1 + x2 - side) / 2), round((y1 + y2 - side) / 2), round(side)
    square = Image.new("RGB", (side, side), GRAY)
    square.paste(image, (-left, -top))
    return square


def count(samples):
    found = Counter(s.label for s in samples)
    return {label: found[i] for i, label in enumerate(LABELS)}
