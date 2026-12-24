"""Train Model 2 (đọc chất liệu): so sánh hai CNN và một vision transformer, xuất model tốt nhất cho trang web.

    python ai-model/cnn/train.py D:/waste-data --check     # đếm ảnh và chạy thử nhanh
    python ai-model/cnn/train.py D:/waste-data
"""
import argparse
import hashlib
import json
import random
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import onnxruntime
import timm
import torch
from data import (
    GRAY,
    LABELS,
    Sample,
    count,
    drop_copies,
    from_caltech,
    from_coco,
    from_folders,
    from_taco,
    load_square,
    split,
    test_photos,
)
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

MODELS = ["mobilenetv3_large_100", "efficientnet_b0", "tf_efficientnetv2_b1", "deit_tiny_patch16_224"]
SIZE = 224
UNKNOWN = LABELS.index("unknown")
HERE = Path(__file__).resolve().parent
WEB = HERE.parent.parent / "static" / "model"

TO_TENSOR = [v2.PILToTensor(), v2.ToDtype(torch.float32, scale=True)]
TRAIN = v2.Compose([
    v2.RandomResizedCrop(SIZE, scale=(0.5, 1), ratio=(0.8, 1.25)),
    v2.RandomHorizontalFlip(),
    v2.RandomRotation(20, fill=GRAY),
    v2.ColorJitter(0.4, 0.3, 0.3, 0.03),
    v2.RandomApply([v2.GaussianBlur(7, (0.5, 2.5))], 0.25),  # tay rung, camera chưa nét
    *TO_TENSOR,
])
EVAL = v2.Compose([v2.Resize((SIZE, SIZE)), *TO_TENSOR])


def shrink_all(samples, folder, threads):
    """Lưu sẵn ô vuông 288 px của từng ảnh, để mỗi vòng train khỏi mở lại ảnh gốc nhiều MB."""
    folder.mkdir(parents=True, exist_ok=True)

    def shrink(sample):
        key = hashlib.md5(f"{sample.path}|{sample.box}|{sample.path.stat().st_mtime_ns}".encode()).hexdigest()
        out = folder / f"{key}.jpg"
        if not out.exists():
            try:
                square = load_square(sample).resize((288, 288), Image.Resampling.LANCZOS)
            except OSError:
                return None
            square.save(out.with_suffix(".tmp"), "JPEG", quality=95)
            out.with_suffix(".tmp").replace(out)  # tắt máy giữa chừng cũng không để lại ảnh dở dang
        return Sample(out, None, sample.label)

    with ThreadPoolExecutor(threads) as pool:
        return [s for s in pool.map(shrink, samples) if s]


def on_street(square, ground):
    """Tách vật khỏi nền trắng rồi đặt lên ảnh mặt đất thật. Trả None nếu ảnh không có nền trắng rõ ràng."""
    pixels = np.asarray(square)
    inside = np.abs(pixels.astype(int) - GRAY[0]).max(2) > 6  # bỏ viền xám do load_square thêm vào
    rows, cols = np.flatnonzero(inside.mean(1) > 0.5), np.flatnonzero(inside.mean(0) > 0.5)
    if len(rows) < 32 or len(cols) < 32:
        return None
    top, left = rows[0], cols[0]
    part = pixels[top:rows[-1] + 1, left:cols[-1] + 1].copy()
    h, w = part.shape[:2]
    corners = [(x, y) for x in (2, w - 3) for y in (2, h - 3) if part[y, x].min() > 215]
    if len(corners) < 3:
        return None
    filled = np.zeros((h + 2, w + 2), np.uint8)
    for corner in corners:
        cv2.floodFill(part, filled, corner, 0, (18,) * 3, (18,) * 3,
                      4 | cv2.FLOODFILL_FIXED_RANGE | cv2.FLOODFILL_MASK_ONLY | (255 << 8))
    thing = 255 - filled[1:-1, 1:-1]
    if not 0.08 < thing.mean() / 255 < 0.85:
        return None
    mask = np.zeros(pixels.shape[:2], np.uint8)
    mask[top:top + h, left:left + w] = cv2.erode(thing, np.ones((3, 3), np.uint8))
    return Image.composite(square, ground.resize(square.size), Image.fromarray(cv2.GaussianBlur(mask, (3, 3), 0)))


class Waste(Dataset):
    """Đọc ảnh bằng nhiều luồng. Không dùng num_workers của DataLoader vì trên Windows mỗi tiến trình phụ
    nạp lại cả PyTorch và làm hết bộ nhớ ảo."""

    def __init__(self, samples, transform, threads, grounds=()):
        self.samples, self.transform, self.grounds = samples, transform, grounds
        self.pool = ThreadPoolExecutor(threads)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        image, label = load_square(self.samples[i]), self.samples[i].label
        if self.grounds and random.random() < 0.5:
            image = on_street(image, load_square(random.choice(self.grounds))) or image
        return self.transform(image), label

    def __getitems__(self, indices):
        return list(self.pool.map(self.__getitem__, indices))


class ForWeb(torch.nn.Module):
    """Gói chuẩn hóa màu và softmax vào trong model, để trang web chỉ cần gửi RGB 0..1."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(model.default_cfg["mean"]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(model.default_cfg["std"]).view(1, 3, 1, 1))

    def logits(self, images):
        return self.model((images - self.mean) / self.std)

    def forward(self, images):
        return self.logits(images).softmax(1)


def scores(truth, guess):
    """Độ chính xác, macro-F1 và confusion matrix (hàng: nhãn đúng, cột: model đoán)."""
    table = np.zeros((len(LABELS), len(LABELS)), int)
    np.add.at(table, (truth, guess), 1)
    f1 = 2 * np.diag(table) / np.maximum(table.sum(0) + table.sum(1), 1)
    return {"accuracy": float(np.diag(table).sum() / table.sum()),
            "macro_f1": float(f1[table.sum(1) > 0].mean()), "confusion": table.tolist()}


def decide(probs, threshold):
    """Nhãn cao điểm nhất, nhưng dưới ngưỡng thì trả unknown."""
    return np.where(probs.max(1) < threshold, UNKNOWN, probs.argmax(1))


@torch.inference_mode()
def predict(net, loader, device):
    net.eval()
    probs, truth = [], []
    for images, labels in loader:
        probs.append(net(images.to(device)).float().cpu().numpy())
        truth.append(labels.numpy())
    return np.concatenate(probs), np.concatenate(truth)


def train_one(name, train, val, grounds, args, device):
    loader = DataLoader(Waste(train, TRAIN, args.threads, grounds), args.batch, shuffle=True, drop_last=True,
                        pin_memory=device == "cuda")
    val_loader = DataLoader(Waste(val, EVAL, args.threads), args.batch)
    net = ForWeb(timm.create_model(name, pretrained=not args.offline, num_classes=len(LABELS))).to(device)
    # Nhãn ít ảnh được tính nặng hơn
    amounts = np.maximum(list(count(train).values()), 1)
    weights = torch.tensor(len(train) / (len(LABELS) * amounts), dtype=torch.float32, device=device)
    loss_of = torch.nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.lr, total_steps=args.epochs * len(loader),
                                                   pct_start=0.15)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    best, best_state = -1, None
    for epoch in range(args.epochs):
        net.train()
        start, total = time.time(), 0
        for images, labels in loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            with torch.autocast(device, enabled=device == "cuda"):
                loss = loss_of(net.logits(images), labels)
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            total += loss.item()
        probs, truth = predict(net, val_loader, device)
        f1 = scores(truth, probs.argmax(1))["macro_f1"]
        print(f"  {name} vòng {epoch + 1}/{args.epochs}: loss {total / len(loader):.3f}, "
              f"macro-F1 {f1:.3f}, {time.time() - start:.0f} giây", flush=True)
        if f1 > best:
            best, best_state = f1, {k: v.cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    probs, truth = predict(net, val_loader, device)
    threshold = max(np.arange(0.30, 0.81, 0.05).round(2),
                    key=lambda t: scores(truth, decide(probs, t))["macro_f1"])
    return net, float(threshold), scores(truth, decide(probs, threshold))


def export(net, path):
    net = net.cpu().eval()
    sample = torch.rand(1, 3, SIZE, SIZE)
    torch.onnx.export(net, (sample,), path, input_names=["images"], output_names=["probs"], opset_version=17,
                      dynamo=False)
    session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
    with torch.inference_mode():
        gap = np.abs(session.run(None, {"images": sample.numpy()})[0] - net(sample).numpy()).max()
    if gap > 1e-3:
        raise SystemExit(f"File ONNX cho kết quả khác PyTorch (lệch {gap:.4f}), không dùng được: {path}")
    return session


def test_onnx(session, exams, threshold):
    """Chấm điểm chính file ONNX mà trang web sẽ dùng, riêng từng bộ ảnh test, đo luôn thời gian trên CPU."""
    samples = [s for exam in exams.values() for s in exam]
    probs, spent = [], []
    for s in samples:
        image = EVAL(load_square(s)).unsqueeze(0).numpy()
        start = time.perf_counter()
        probs.append(session.run(None, {"images": image})[0][0])
        spent.append(time.perf_counter() - start)
    truth, guess = np.array([s.label for s in samples]), decide(np.array(probs), threshold)
    result, start = {"all": scores(truth, guess), "cpu_ms": 1000 * float(np.median(spent))}, 0
    for name, exam in exams.items():
        result[name] = scores(truth[start:start + len(exam)], guess[start:start + len(exam)])
        start += len(exam)
    return result


def overall(result):
    """Một con số để chọn model: trung bình macro-F1 của các bộ test đủ tin cậy.

    Bộ có nhãn nào dưới 10 ảnh thì chỉ in ra để tham khảo, vì sai một ảnh là điểm đã đổi hẳn.
    """
    big = [r["macro_f1"] for name, r in result.items() if name not in ("all", "cpu_ms")
           and min(n for n in map(sum, r["confusion"]) if n) >= 10]
    return float(np.mean(big)) if big else result["all"]["macro_f1"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--batch", type=int, default=64, help="giảm còn 32 nếu báo hết bộ nhớ GPU")
    parser.add_argument("--threads", type=int, default=8, help="số luồng đọc ảnh")
    parser.add_argument("--check", action="store_true", help="chạy thử nhanh, không ghi đè model của trang web")
    parser.add_argument("--offline", action="store_true", help="không tải trọng số có sẵn (chỉ để kiểm tra code)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Chạy trên:", torch.cuda.get_device_name() if device == "cuda" else "CPU (rất chậm, xem README)")
    print("Đang đếm ảnh và loại ảnh trùng, có thể mất vài phút...", flush=True)
    street, street_test = from_taco(args.data / "taco")
    sources = {"garbage": from_folders(args.data / "garbage"), "realwaste": from_folders(args.data / "realwaste"),
               "coco": from_coco(args.data / "coco"), "caltech": from_caltech(args.data / "caltech"), "taco": street}
    exams = {name: test_photos(args.data / name) for name in ("my-photos", "web-photos")}
    total = sum(map(len, exams.values()))
    exams = {name: drop_copies(found, [args.data / "garbage", args.data / "realwaste"]) for name, found in exams.items()}
    print(f"Bỏ {total - sum(map(len, exams.values()))}/{total} ảnh test vì là bản chép từ bộ dữ liệu dạy")
    exams = {name: found for name, found in {"taco": street_test, **exams}.items() if found}
    for name, found in [*sources.items(), *((f"TEST {name}", found) for name, found in exams.items())]:
        print(f"{name}: {len(found)} ảnh {count(found)}")
    everything = [s for found in sources.values() for s in found]
    empty = [label for label, n in count(everything).items() if n == 0]
    if empty or not exams:
        raise SystemExit(f"Thiếu dữ liệu (nhãn trống: {', '.join(empty) or 'không'}; bộ test: {len(exams)}). "
                         f"Kiểm tra {args.data}")
    if args.check:
        everything, args.epochs = everything[::max(1, len(everything) // 400)], 1
        exams = {name: found[::max(1, len(found) // 60)] for name, found in exams.items()}

    train, val = split(everything)
    roads = {s.path for s in street}
    print("Đang thu nhỏ ảnh (lần đầu mất vài phút, lần sau dùng lại)...", flush=True)
    small = args.data / "cache"
    grounds = [s for s in train if s.path in roads and LABELS[s.label] == "not_waste"]
    grounds = shrink_all(grounds, small, args.threads)
    # Rác ngoài đường được xem hai lần mỗi vòng, vì đó là thứ camera sẽ gặp
    train = shrink_all(train + [s for s in train if s.path in roads], small, args.threads)
    val = shrink_all(val, small, args.threads)
    exams = {name: shrink_all(found, small, args.threads) for name, found in exams.items()}
    print(f"Train {len(train)} ảnh, validation {len(val)} ảnh, test {sum(map(len, exams.values()))} ảnh")

    runs = HERE / "runs"
    runs.mkdir(exist_ok=True)
    report = {}
    if (WEB / "waste.onnx").exists():
        info = json.loads((WEB / "waste.json").read_text(encoding="utf-8"))
        session = onnxruntime.InferenceSession(WEB / "waste.onnx", providers=["CPUExecutionProvider"])
        report["đang dùng"] = {"model": info["model"], "threshold": info["threshold"],
                               "test": test_onnx(session, exams, info["threshold"])}
    for name in args.models:
        net, threshold, on_val = train_one(name, train, val, grounds, args, device)
        session = export(net, runs / f"{name}.onnx")
        report[name] = {"threshold": threshold, "val": on_val, "test": test_onnx(session, exams, threshold)}
        (runs / "report.json").write_text(json.dumps({"labels": LABELS, "models": report}, indent=1), encoding="utf-8")

    print(f"\nmacro-F1{'':<18}" + "".join(f"{c:>12}" for c in exams) + f"{'chung':>12}{'CPU ms':>9}")
    for name, r in report.items():
        print(f"{name:<26}" + "".join(f"{r['test'][c]['macro_f1']:>12.3f}" for c in exams)
              + f"{overall(r['test']):>12.3f}{r['test']['cpu_ms']:>9.1f}")
    best = max(report, key=lambda name: overall(report[name]["test"]))
    if args.check:
        print("Chạy thử xong, model của trang web giữ nguyên.")
    elif best == "đang dùng":
        print("Không model mới nào tốt hơn. Giữ model đang dùng.")
    else:
        shutil.copy(runs / f"{best}.onnx", WEB / "waste.onnx")
        info = {"model": best, "labels": LABELS, "threshold": report[best]["threshold"]}
        (WEB / "waste.json").write_text(json.dumps(info), encoding="utf-8")
        print(f"Tốt nhất: {best}. Đã chép vào {WEB}")


if __name__ == "__main__":
    main()
