import json
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ai-model" / "cnn"))
import data  # noqa: E402


def save(path, color, size=(40, 20)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)
    return path


def test_folders_map_to_labels_and_skip_copies(tmp_path):
    save(tmp_path / "original" / "cardboard" / "a.png", "red")
    save(tmp_path / "original" / "cardboard" / "same.png", "red")
    save(tmp_path / "standardized_256" / "cardboard" / "a.png", "blue")
    save(tmp_path / "original" / "trash" / "b.png", "green")
    save(tmp_path / "RealWaste" / "Food Organics" / "c.png", "yellow")
    found = data.count(data.from_folders(tmp_path))
    assert found == {"paper": 1, "plastic": 0, "metal": 0, "organic": 1, "not_waste": 0, "unknown": 0}


def test_coco_takes_people_but_not_bottles(tmp_path):
    save(tmp_path / "val2017" / "1.jpg", "red", (300, 300))
    note = {"image_id": 1, "iscrowd": 0}
    (tmp_path / "instances_val2017.json").write_text(json.dumps({
        "categories": [{"id": 1, "name": "person"}, {"id": 2, "name": "bottle"}],
        "images": [{"id": 1, "file_name": "1.jpg"}],
        "annotations": [{**note, "category_id": 1, "bbox": [10, 20, 100, 200]},
                        {**note, "category_id": 1, "bbox": [0, 0, 20, 20]},
                        {**note, "category_id": 2, "bbox": [10, 20, 100, 200]}],
    }))
    [sample] = data.from_coco(tmp_path)
    assert sample.box == (10, 20, 110, 220)
    assert data.LABELS[sample.label] == "not_waste"


def test_caltech_keeps_household_items_and_limits_each_kind(tmp_path):
    for i in range(data.PER_CALTECH_CLASS + 5):
        save(tmp_path / "256_ObjectCategories" / "003.backpack" / f"{i:03}.jpg", "red")
    save(tmp_path / "256_ObjectCategories" / "246.wine-bottle" / "0.jpg", "red")
    assert data.count(data.from_caltech(tmp_path))["not_waste"] == data.PER_CALTECH_CLASS


def test_taco_gives_materials_and_clean_background(tmp_path):
    images, notes = [], []
    for i in range(40):
        save(tmp_path / "batch_1" / f"{i}.jpg", "green", (1000, 800))
        images.append({"id": i, "file_name": f"batch_1/{i}.jpg", "width": 1000, "height": 800})
        notes += [{"image_id": i, "category_id": c, "bbox": [50, 50, side, 60]} for c, side in ((1, 200), (1, 20), (2, 200))]
    (tmp_path / "annotations.json").write_text(json.dumps({
        "categories": [{"id": 1, "name": "Drink can"}, {"id": 2, "name": "Cigarette"}],
        "images": images, "annotations": notes}))
    train, test = data.from_taco(tmp_path)
    assert test and not {s.path for s in train} & {s.path for s in test}
    cans = [s for s in train + test if data.LABELS[s.label] == "metal"]
    ground = [s for s in train + test if data.LABELS[s.label] == "not_waste"]
    assert len(cans) == 40 and cans[0].box == (50, 50, 250, 110)
    assert ground and all(s.box[0] >= 250 or s.box[1] >= 110 for s in ground)


def test_same_photo_never_in_both_train_and_validation():
    samples = [data.Sample(Path(f"{i // 3}.jpg"), (i, 0, i + 9, 9), 4) for i in range(60)]
    train, val = data.split(samples)
    assert len(train) + len(val) == 60 and val
    assert not {s.path for s in train} & {s.path for s in val}


def test_square_keeps_object_centered_with_gray_border(tmp_path):
    square = data.load_square(data.Sample(save(tmp_path / "a.png", "red"), None, 0))
    assert square.size == (40, 40)
    assert square.getpixel((20, 2)) == data.GRAY and square.getpixel((20, 20)) == (255, 0, 0)


def test_exam_photo_copied_from_the_dataset_is_ignored(tmp_path):
    (tmp_path / "dataset").mkdir()
    exam = tmp_path / "dataset" / "exam.png"
    scene = Image.linear_gradient("L").rotate(30).convert("RGB")
    scene.save(exam)
    scene.resize((120, 120)).save(tmp_path / "copy.jpg", quality=60)
    scene.rotate(180).save(tmp_path / "other.png")
    copy, other = (data.Sample(tmp_path / name, None, 0) for name in ("copy.jpg", "other.png"))
    assert data.drop_copies([copy, other], [tmp_path / "dataset"]) == [other]


def test_labels_match_the_app():
    page = (Path(__file__).resolve().parent.parent / "static" / "index.html").read_text(encoding="utf-8")
    assert all(f"{label}:" in page for label in data.LABELS)
