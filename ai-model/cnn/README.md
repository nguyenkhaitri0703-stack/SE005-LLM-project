# Train model đọc chất liệu

So sánh ba CNN (MobileNetV3-Large, EfficientNet-B0, EfficientNetV2-B1) và một vision transformer nhỏ (DeiT-Tiny). Model nào tốt hơn model đang dùng thì được chép vào `static/model/waste.onnx` cho trang web. **Chỉ cần đọc phần này nếu muốn train lại**, vì model đã train có sẵn trong `static/model/`. Cần máy Windows có GPU NVIDIA. Lần train đầy đủ của nhóm mất hơn 4 giờ trên RTX 4050. Hướng dẫn đặt mọi thứ nặng ở ổ D; máy không có ổ D thì đổi đường dẫn.

## 1. Cài đặt (một lần)

```powershell
cd "C:\đường\dẫn\tới\SE005-LLM-project"
$env:TMP = $env:TEMP = "D:\waste-tmp"; mkdir D:\waste-tmp -Force
python -m venv D:\waste-venv
D:\waste-venv\Scripts\python -m pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu132
D:\waste-venv\Scripts\python -m pip install --no-cache-dir -r ai-model/cnn/requirements.txt
D:\waste-venv\Scripts\python -c "import torch; print(torch.cuda.is_available())"
```

Dòng cuối phải in `True`. Nếu in `False`, cập nhật driver NVIDIA rồi thử lại.

## 2. Dữ liệu

```
D:\waste-data\
  garbage\     Garbage Dataset  https://www.kaggle.com/datasets/sumn2u/garbage-classification-v2 (cần tài khoản Kaggle)
  realwaste\   RealWaste        https://archive.ics.uci.edu/dataset/908/realwaste
  coco\        COCO val2017     lệnh tải ở dưới
  taco\        TACO             https://zenodo.org/records/3587843 (rác thật ngoài đường)
  caltech\     Caltech-256      không bắt buộc, đồ vật thường ngày; lệnh tải ở dưới
  my-photos\   ảnh test tự chụp, chia thư mục: paper plastic metal organic not_waste unknown
  web-photos\  ảnh test lấy trên internet, chia thư mục như trên
```

```powershell
mkdir D:\waste-data\garbage, D:\waste-data\realwaste, D:\waste-data\coco -Force
"paper","plastic","metal","organic","not_waste","unknown" | % { mkdir "D:\waste-data\my-photos\$_", "D:\waste-data\web-photos\$_" -Force }
cd D:\waste-data\coco
curl.exe -O http://images.cocodataset.org/zips/val2017.zip
curl.exe -O http://images.cocodataset.org/annotations/annotations_trainval2017.zip
tar -xf val2017.zip; tar -xf annotations_trainval2017.zip
```

```powershell
mkdir D:\waste-data\caltech -Force
cd D:\waste-data\caltech
curl.exe -L -O https://data.caltech.edu/records/nyy15-4j048/files/256_ObjectCategories.tar
tar -xf 256_ObjectCategories.tar
```

Các bộ còn lại tải bằng trình duyệt, rồi giải nén vào đúng thư mục `garbage`, `realwaste` và `taco`. Tên thư mục con bên trong giữ nguyên.

`my-photos` và `web-photos` chỉ dùng để test, được chấm điểm riêng. Ảnh test là bản chép từ Garbage Dataset hoặc RealWaste sẽ tự bị bỏ. 20% số ảnh TACO cũng được giữ lại làm bộ test rác ngoài đường.

## 3. Chạy

```powershell
cd "C:\đường\dẫn\tới\SE005-LLM-project"
$env:HF_HOME = "D:\waste-hf"
D:\waste-venv\Scripts\python ai-model/cnn/train.py D:/waste-data --check
D:\waste-venv\Scripts\python ai-model/cnn/train.py D:/waste-data
```

`--check` đếm ảnh và chạy thử nhanh. Chạy được thì mới chạy lệnh thứ hai.

| Lỗi | Cách xử lý |
|---|---|
| `CUDA out of memory` | thêm `--batch 32` |
| `paging file is too small` | đóng bớt trình duyệt, game, Docker rồi chạy lại |
| `Chưa có ảnh nào cho nhãn ...` | giải nén sai thư mục |

Kết quả chi tiết (confusion matrix, ngưỡng, thời gian) nằm ở `ai-model/cnn/runs/report.json` trên máy đã train (không đưa lên GitHub). Bảng kết quả của nhóm có trong [README chính](../../README.md#kết-quả).

## 4. Train model tìm vật (YOLO26n)

YOLO có sẵn khoanh tốt đồ vật thường ngày nhưng hay bỏ sót rác. Bước này dạy thêm bằng ảnh rác ngoài đường (TACO), trộn với COCO để không quên đồ vật cũ.

Tải `TACO.zip` (2,7 GB) từ https://zenodo.org/records/3587843 vào `D:\waste-data\taco`, rồi:

```powershell
cd D:\waste-data\taco
tar -xf TACO.zip
cd "C:\đường\dẫn\tới\SE005-LLM-project"
$env:TMP = $env:TEMP = "D:\waste-tmp"
D:\waste-venv\Scripts\python -m pip install --no-cache-dir -r ai-model/cnn/requirements.txt
D:\waste-venv\Scripts\python ai-model/cnn/train_detector.py D:/waste-data --check
D:\waste-venv\Scripts\python ai-model/cnn/train_detector.py D:/waste-data
```

Script so model mới với model cũ trên ảnh chưa dùng để dạy, và chỉ thay `static/model/yolo26n.onnx` khi model mới tốt hơn.

## Nguồn dữ liệu

- S. Kunwar, *The Garbage Dataset (GD)*, arXiv:2602.10500.
- S. Single, S. Iranmanesh, R. Raad, *RealWaste*, UCI Machine Learning Repository, doi:10.24432/C5SS4G. CC BY 4.0.
- T.-Y. Lin và cộng sự, *Microsoft COCO: Common Objects in Context*, https://cocodataset.org.
- P. F. Proença, P. Simões, *TACO: Trash Annotations in Context for Litter Detection*, arXiv:2003.06975.
- G. Griffin, A. Holub, P. Perona, *Caltech 256*, CaltechDATA, https://data.caltech.edu/records/nyy15-4j048.
