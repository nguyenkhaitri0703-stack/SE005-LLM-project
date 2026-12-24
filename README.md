# SE005-LLM-project
SE005 LLM project

BÁO CÁO CHUNG:
1. Đặt vấn đề

Phân loại rác ngay từ đầu là bước quan trọng để việc tái chế hiệu quả. Tuy nhiên, nhiều người không chắc một món đồ cụ thể thuộc loại nào nên bỏ nhầm thùng, hoặc bỏ chung tất cả vào một chỗ. Rác bị lẫn làm việc tái chế khó hơn và tốn công xử lý ở các khâu sau.

Tra cứu bằng chữ cũng không tiện, vì người dùng phải biết tên và chất liệu của món đồ, trong khi chỉ cần nhìn là phân biệt được. Từ đó, nhóm đề xuất một ứng dụng web: người dùng đưa ảnh, video hoặc camera vào một món đồ, hệ thống dùng mô hình AI nhận diện và cho biết món đồ đó là giấy, nhựa, kim loại, rác hữu cơ, không phải rác hay chất liệu khác.

2. Người dùng mục tiêu

Người dân và hộ gia đình muốn bỏ rác đúng thùng nhưng chưa chắc về loại rác.
Sinh viên, học sinh (ký túc xá, trường học) cần một cách tra cứu nhanh, dễ dùng.
Người mới bắt đầu tập phân loại rác và muốn có hướng dẫn trực quan.

3. Yêu cầu và Input/Output

Yêu cầu chức năng: nhận một ảnh, một video có sẵn hoặc hình trực tiếp từ camera; phân loại món đồ vào đúng một trong sáu nhãn; hiển thị kết quả cho người dùng.
Yêu cầu phi chức năng: giao diện đơn giản, dễ dùng; chạy cục bộ bằng Docker; thời gian phản hồi đủ nhanh.
Input: một ảnh (jpg, png hoặc webp), một video, hoặc camera của điện thoại hay laptop.
Output: một nhãn duy nhất cho mỗi món đồ: paper, plastic, metal, organic, not_waste hoặc unknown.
Phạm vi: mỗi lần đọc một món đồ. Thủy tinh, pin, vải và các chất liệu khác được trả về là unknown.

![CI](https://github.com/nguyenkhaitri0703-stack/SE005-LLM-project/actions/workflows/ci.yml/badge.svg)

Ứng dụng web phân loại rác bằng AI, nhận ảnh, video hoặc camera trực tiếp.

| Model | Chạy ở đâu | Việc |
|---|---|---|
| YOLO26n | Trong trình duyệt | Tìm vị trí món đồ |
| EfficientNet-B0 (nhóm tự train) | Trong trình duyệt | Đọc chất liệu |
| `qwen3-vl:2b-instruct` (qua Ollama) | Trên máy chủ | Ý kiến thứ hai, khi bấm "Ask the larger AI (Qwen)" |

Ảnh và video không rời máy người dùng, trừ một ảnh được gửi đi khi hỏi Qwen. Lần đầu mở trang cần có mạng để tải ONNX Runtime Web và model.
 
## Cách chạy: chọn một trong các cách
 
| # | Cách | Khi nào dùng | Kết quả |
|---|---|---|---|
| 1 | Docker (web + model) | Muốn chạy cả hệ thống bằng một lệnh | Web + model thật |
| 2 | Docker + GPU NVIDIA | Như cách 1, máy có card NVIDIA | Nhanh hơn nhiều |
| 3 | Docker chỉ cho web, model chạy bằng Ollama Desktop | Đã cài Ollama Desktop, muốn dùng GPU của nó | Web + model thật |
| 4 | Không Docker (Python + Ollama Desktop) | Đang sửa code, muốn chạy nhanh | Web + model thật |
| 5 | Chỉ thử model | Kiểm tra model và prompt, không cần web | In nhãn của ảnh mẫu |
 
Cần có sẵn: Git, Python 3.11+ (cách 4, 5), Docker Desktop (cách 1, 2, 3, 5), Ollama Desktop (cách 3, 4, và cách 5 khi không dùng Docker).
Mở trang web ở **http://localhost:8000** (cách 1 đến 4). Mọi lệnh chạy ở thư mục gốc của dự án (thư mục có `web.py`), trừ khi ghi khác.
 
### 1. Docker (web + model)
 
```bash
docker compose up --build
```
 
Lần đầu Docker tải model vài GB, trang web chỉ chạy được sau khi tải xong. Các lần sau model đã nằm trong volume nên khởi động nhanh.
 
```bash
docker compose down        # tắt (giữ model đã tải)
docker compose down -v     # tắt và xóa luôn model (lần sau tải lại)
```
 
### 2. Docker + GPU NVIDIA
 
Cần driver NVIDIA mới, Docker Desktop dùng WSL2 (Windows).
 
```bash
docker compose -f compose.yaml -f ai-model/ai-model/compose.gpu.yaml up --build
```
 
### 3. Docker chỉ cho web, model chạy bằng Ollama Desktop
 
Ollama Desktop trên máy tự dùng GPU nếu driver ổn. Container web gọi nó qua `host.docker.internal`:
 
```bash
ollama pull qwen3-vl:2b-instruct
docker build -t waste-api .
docker run -p 8000:8000 -e OLLAMA_URL=http://host.docker.internal:11434 waste-api
```
 
Nếu bỏ `-e OLLAMA_URL=...` thì web vẫn mở được nhưng bấm "Phân loại" sẽ báo không kết nối được Ollama.
 
### 4. Không Docker (Python + Ollama Desktop)
 
```powershell
ollama pull qwen3-vl:2b-instruct
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn web:app --port 8000
```
 
Linux/macOS: kích hoạt bằng `source .venv/bin/activate`. Nhớ bật Ollama Desktop trước khi bấm "Phân loại".
 
### 5. Chỉ thử model (không cần web)
 
```bash
cd ai-model/ai-model
docker compose run --build --rm ai-model          # chạy 6 ảnh mẫu bằng Docker
docker compose down
# có GPU: thêm  -f compose.yaml -f compose.gpu.yaml  sau "docker compose"
```
 
Không dùng Docker: `pip install -r requirements.txt`, rồi `python smoke_test.py` (hoặc `python smoke_test.py anh1.jpg anh2.png`). Kết quả ghi ở `results/last_run.csv`. Chi tiết xem `ai-model/ai-model/README.md`.
 
## Kiểm tra code (giống CI)
 
```bash
pip install -r requirements.txt -r requirements-dev.txt
ruff check .
pytest --cov=app test/
```
 
## Kết quả trả về
 
`POST /predict` (field `file`, ảnh jpg/png/webp) trả `{"label": "..."}` với một trong: `paper`, `plastic`, `metal`, `organic`, `not_waste`, `unknown`. Khi Ollama tắt hoặc chưa có model, API trả lỗi 503 kèm thông báo.
 
## Lỗi thường gặp
 
| Triệu chứng | Cách xử lý |
|---|---|
| `Activate.ps1 cannot be loaded because running scripts is disabled` | Chạy `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` rồi kích hoạt lại |
| Trang báo `Cannot reach Ollama` | Bật Ollama Desktop (cách 3, 4) hoặc kiểm tra container `ollama` đang chạy (cách 1, 2) |
| Trang báo `Model ... is not downloaded` | Chạy `ollama pull qwen3-vl:2b-instruct` |
| Phân loại rất chậm, `ollama ps` ghi CPU | Cập nhật driver NVIDIA, khởi động lại Ollama; dùng cách 2 hoặc 3 |
| `port 11434 already in use` khi chạy cách 5 | Tắt Ollama Desktop hoặc đặt `OLLAMA_PORT=11435` |
| Lần phân loại đầu rất lâu | Bình thường, model đang nạp vào bộ nhớ; các lần sau nhanh hơn |
 
Lưu ý triển khai: CD đang tự deploy lên Render, nhưng Render không có Ollama nên trên trang đã deploy chỉ nút hỏi Qwen báo lỗi, còn Photo, Video và Camera vẫn chạy. Camera cần trang mở bằng HTTPS hoặc localhost.
 
## Cấu trúc
 
| Thư mục / file | Việc của nó |
|---|---|
| `static/index.html` | Giao diện web: ba tab Photo, Video, Camera |
| `static/ai.js`, `static/scan.js` | Chạy model trong trình duyệt; logic khung, giữ yên và ghép đoạn video |
| `static/model/` | Model tìm vật và model đọc chất liệu |
| `app/app.py`, `web.py` | Backend FastAPI và gắn giao diện vào cùng một server |
| `app/model.py` | Cầu nối: gọi `classifier.py` và đổi nhãn về chữ thường |
| `ai-model/ai-model/` | Phần Qwen: `classifier.py`, `prompt.txt`, test và ảnh mẫu |
| `ai-model/cnn/` | Code train hai model chạy trong trình duyệt, nguồn dữ liệu |
| `compose.yaml`, `Dockerfile` | Chạy web + Ollama bằng Docker |
| `.github/workflows/` | CI (lint, test, build Docker) và CD (deploy Render) |
| `test/` | Test của backend |
 
---

## Giấy phép
Dự án dùng giấy phép AGPL-3.0 (xem file `LICENSE`) vì có sử dụng Ultralytics YOLO26.

## Giấy phép

Dự án dùng giấy phép AGPL-3.0 (xem `LICENSE`) vì có sử dụng Ultralytics YOLO26. Nguồn dữ liệu train ghi ở `ai-model/cnn/README.md`.
