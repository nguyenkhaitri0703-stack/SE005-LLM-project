# AI Waste Classifier

![CI](https://github.com/nguyenkhaitri0703-stack/SE005-LLM-project/actions/workflows/ci.yml/badge.svg)

Ứng dụng web nhận diện chất liệu của rác từ **ảnh**, **video** hoặc **camera trực tiếp**, dùng được trên điện thoại và laptop. Đồ án môn SE005 (Giới thiệu ngành Kỹ thuật phần mềm), chủ đề Waste classification.

![Kết quả mẫu: giấy, rác hữu cơ và kim loại](docs/images/ket-qua-mau.png)

**Mục lục:** [Chạy nhanh](#chạy-nhanh) · [Cách dùng](#cách-dùng) · [Thêm Qwen](#thêm-qwen-không-bắt-buộc) · [Mở trên điện thoại](#mở-trên-điện-thoại) · [Cách hoạt động](#cách-hoạt-động) · [Các model](#các-model) · [Kết quả](#kết-quả) · [Hạn chế](#hạn-chế) · [Lỗi thường gặp](#lỗi-thường-gặp) · [Cho người phát triển](#cho-người-phát-triển) · [Giới thiệu dự án](#giới-thiệu-dự-án) · [Giấy phép](#giấy-phép)

## Chạy nhanh

Hai model chính đã nằm sẵn trong repo, **không cần tải model, không cần GPU, không cần Ollama**. Chọn một trong hai cách.

Tải code về trước (cần [Git](https://git-scm.com)):

```bash
git clone https://github.com/nguyenkhaitri0703-stack/SE005-LLM-project.git
cd SE005-LLM-project
```

### Cách A: Python

Cần [Python](https://www.python.org/downloads/) 3.11 trở lên.

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m uvicorn web:app --port 8000
```

Linux / macOS:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m uvicorn web:app --port 8000
```

### Cách B: Docker

Cần [Docker Desktop](https://www.docker.com/products/docker-desktop/) đang mở.

```bash
docker build -t waste-api .
docker run --rm -p 8000:8000 waste-api
```

### Mở trang

Vào **http://localhost:8000** (không phải `0.0.0.0:8000`). Bấm `Ctrl+C` trong cửa sổ lệnh để tắt.

Trình duyệt cần có mạng để tải bộ chạy AI (ONNX Runtime Web) từ CDN. Nên dùng bản mới của Chrome hoặc Edge.

## Cách dùng

| Tab | Các bước |
|---|---|
| **Photo** | Chọn ảnh jpg, png hoặc webp (tối đa 20 MB), bấm **Classify** |
| **Video** | Chọn video, bấm **Analyse**. Kết quả là danh sách các đoạn, bấm vào một dòng để nhảy tới đoạn đó |
| **Camera** | Bấm **Open camera**, đưa một món đồ vào giữa khung và giữ yên khoảng một giây. Nếu không thấy khung, chạm vào món đồ hoặc bấm **Scan now** |

Để kết quả đúng hơn: quét **từng món một**, lại gần, đủ sáng.

| Nhãn | Nghĩa | Trang hiển thị |
|---|---|---|
| `paper` | Giấy, bìa carton | Recyclable waste, Paper |
| `plastic` | Nhựa | Recyclable waste, Plastic |
| `metal` | Kim loại | Recyclable waste, Metal |
| `organic` | Thức ăn thừa, lá cây | Organic waste |
| `not_waste` | Người, đồ dùng, cảnh vật | Not waste |
| `unknown` | Thủy tinh, pin, vải, giày, hoặc model không chắc | Other material / unclear |

## Thêm Qwen (không bắt buộc)

Nút **Ask the larger AI (Qwen)** hỏi thêm ý kiến của `qwen3-vl:2b-instruct`, một model ngôn ngữ có thể nhìn ảnh, chạy qua Ollama. Không cài phần này thì nút đó báo lỗi, còn Photo, Video và Camera vẫn chạy bình thường. Model nặng vài GB, nên có GPU.

### Có Ollama trên máy

1. Cài và mở [Ollama](https://ollama.com/download).
2. Tải model:

```bash
ollama pull qwen3-vl:2b-instruct
```

3. Chạy web:
   - **Cách A (Python):** chạy như trên, web tự tìm Ollama ở cổng 11434.
   - **Cách B (Docker Desktop):** thêm địa chỉ của Ollama vào lệnh:

```bash
docker run --rm -p 8000:8000 -e OLLAMA_URL=http://host.docker.internal:11434 waste-api
```

### Để Docker lo tất cả

Lệnh này chạy cả web lẫn Ollama và tự tải model. Lần đầu trang web chỉ mở được sau khi tải xong model.

```bash
docker compose up --build
```

Có card NVIDIA (Windows: Docker Desktop dùng WSL2):

```bash
docker compose -f compose.yaml -f ai-model/ai-model/compose.gpu.yaml up --build
```

Tắt: `docker compose down`. Tắt và xóa luôn model đã tải: `docker compose down -v`.

### Biến môi trường

| Biến | Mặc định | Việc |
|---|---|---|
| `OLLAMA_URL` | `http://127.0.0.1:11434` | Địa chỉ Ollama |
| `MODEL` | `qwen3-vl:2b-instruct` | Tên model trong Ollama |

## Mở trên điện thoại

Trình duyệt chỉ cho dùng camera khi trang mở bằng HTTPS hoặc `localhost`, nên điện thoại không mở camera được qua địa chỉ IP của laptop. Cách đơn giản là dùng [Cloudflare Tunnel](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/) để tạo một link HTTPS tạm thời:

1. Chạy web trên laptop như ở phần [Chạy nhanh](#chạy-nhanh).
2. Cài `cloudflared` (Windows: `winget install Cloudflare.cloudflared`), rồi mở cửa sổ lệnh mới:

```bash
cloudflared tunnel --url http://localhost:8000
```

3. Mở link `https://....trycloudflare.com` vừa hiện ra trên điện thoại.

Mỗi lần chạy lại lệnh sẽ có link mới. Ai có link cũng mở được trang, nên tắt lệnh khi dùng xong.

## Cách hoạt động

```mermaid
flowchart LR
  subgraph browser["Trình duyệt"]
    A["Ảnh / Video / Camera"] --> B["YOLO26n: tìm món đồ"]
    B --> C["EfficientNet-B0: đọc chất liệu"]
    C --> D["Nhãn và độ chắc chắn"]
  end
  D -. "khi bấm hỏi Qwen" .-> E["Máy chủ FastAPI"]
  E -.-> F["Qwen3-VL qua Ollama"]
```

1. **Tìm món đồ:** YOLO26n đọc hình 416×416 và trả về các khung. Khung gần giữa màn hình nhất được chọn.
2. **Giữ yên:** với camera, khung phải gần như đứng yên thì mới bắt đầu quét. Nhờ vậy model không đọc hình bị nhòe.
3. **Đọc chất liệu:** phần ảnh được chọn đưa về 224×224 cho EfficientNet-B0. Camera lấy trung bình 5 lần đọc.
4. **Quyết định:** lấy nhãn có xác suất cao nhất. Nếu thấp hơn 30% thì trả `unknown`.

Video được lấy 2 hình mỗi giây, tối đa 120 hình (video dài thì lấy thưa hơn). Các hình liên tiếp cùng nhãn được gộp thành một đoạn.

Hai model chạy bằng ONNX Runtime Web ngay trên máy người dùng: ưu tiên GPU (WebGPU), không có thì dùng CPU (WebAssembly). **Ảnh và video không rời khỏi máy**, trừ một hình được gửi tới máy chủ khi bấm hỏi Qwen.

## Các model

| Model | Loại | Việc | Dung lượng | Nguồn |
|---|---|---|---|---|
| YOLO26n | CNN tìm vật | Vẽ khung quanh món đồ | 9,9 MB | Ultralytics, nhóm train thêm trên TACO và COCO |
| EfficientNet-B0 | CNN phân loại | Đọc chất liệu | 16 MB | timm, nhóm train thêm trên 5 bộ dữ liệu |
| `qwen3-vl:2b-instruct` | Model ngôn ngữ có thị giác | Ý kiến thứ hai | Vài GB | Ollama, không train, dùng prompt |

**Vì sao không chỉ dùng Qwen?** Bản đầu của dự án gửi mọi ảnh tới Qwen, mất khoảng 1,9 giây mỗi ảnh trên RTX 4050 nên không quét trực tiếp được. Theo góp ý của giảng viên, nhóm chuyển sang CNN và so sánh với một vision transformer.

**Dữ liệu train model chất liệu:** 23.928 ảnh từ Garbage Dataset, RealWaste, COCO, TACO và Caltech-256, thêm 3.742 ảnh để theo dõi lúc train. Nguồn và cách train lại nằm ở [`ai-model/cnn/README.md`](ai-model/cnn/README.md).

## Kết quả

### Ảnh mẫu

Sáu ảnh trong [`ai-model/ai-model/tests/images`](ai-model/ai-model/tests/images), chạy trên trang web:

| Ảnh | Kết quả | Độ chắc chắn |
|---|---|---|
| `metal_waste.jpg` | metal | 89% |
| `plastic_waste.jpg` | plastic | 60% |
| `paper_waste.jpg` | paper | 63% |
| `organic_waste.jpg` | organic | 92% |
| `not_waste.jpg` | not_waste | 62% |
| `unknown.jpg` (ảnh người) | not_waste | 76% |

Đây chỉ là ví dụ, không phải thước đo độ chính xác. Con số có thể lệch vài phần trăm giữa các máy.

### So sánh các model đọc chất liệu

Chấm trên 879 mẫu cắt từ TACO (ảnh rác ngoài đường). Các ảnh này được giữ riêng, không dùng để train.

| Model | Loại | Độ chính xác | Macro-F1 | Thời gian mỗi ảnh (CPU) |
|---|---|---|---|---|
| MobileNetV3-Large | CNN | 78,4% | 0,673 | 3,6 ms |
| **EfficientNet-B0 (đang dùng)** | CNN | **81,5%** | **0,706** | 9,9 ms |
| EfficientNetV2-B1 | CNN | 81,3% | 0,702 | 10,0 ms |
| DeiT-Tiny | Vision transformer | 76,2% | 0,633 | 13,7 ms |

Bản EfficientNet-B0 đầu tiên, khi chưa học ảnh TACO, chỉ đạt 31,9% trên cùng bộ này.

Kết quả của model đang dùng theo từng nhãn:

| Nhãn | Số mẫu | Nhận đúng |
|---|---|---|
| paper | 100 | 58,0% |
| plastic | 378 | 82,5% |
| metal | 89 | 67,4% |
| not_waste | 282 | 96,1% |
| unknown | 30 | 50,0% |
| organic | 0 | Chưa đo được |

### Model tìm vật

| Ảnh test | YOLO26n gốc | Sau khi train thêm |
|---|---|---|
| Tìm được rác ngoài đường (TACO) | 9,4% | **51,2%** |
| Tìm được đồ vật thường ngày (COCO) | 43,2% | 37,6% |

Đổi lại, model mới vẽ thừa khung nhiều hơn.

## Hạn chế

- Điểm ở trên đo trên TACO, mà một phần ảnh TACO khác cũng được dùng để train. Rác chụp ở nơi khác có thể cho kết quả thấp hơn. Nhóm chưa có bộ ảnh tự chụp đủ lớn để đo.
- Giấy hay bị nhầm thành nhựa (30 trên 100 mẫu).
- Một đống rác lẫn nhiều chất liệu cho kết quả không đáng tin.
- Model tìm vật còn bỏ sót khoảng một nửa số rác trong TACO. Khi đó hãy chạm vào món đồ để quét.
- Đây là công cụ tham khảo. Quy định phân loại rác khác nhau theo từng địa phương.

## Lỗi thường gặp

| Triệu chứng | Cách xử lý |
|---|---|
| `http://0.0.0.0:8000` không mở được | Dùng `http://localhost:8000` |
| Đứng mãi ở "Loading the AI…" | Kiểm tra mạng, đợi một phút, rồi thử lại trong cửa sổ ẩn danh |
| `The AI engine could not be downloaded` | Trình duyệt không tải được từ `cdn.jsdelivr.net`. Kiểm tra mạng hoặc đổi mạng rồi tải lại trang |
| Camera không mở trên điện thoại | Trang phải là HTTPS, xem [Mở trên điện thoại](#mở-trên-điện-thoại). Kiểm tra quyền camera của trình duyệt |
| `port is already allocated` | Một bản khác đang chạy. Tắt nó, hoặc dùng `-p 8001:8000` rồi mở cổng 8001 |
| `cannot connect to the Docker daemon` | Mở Docker Desktop và đợi nó chạy xong |
| `Cannot reach Ollama` | Mở Ollama. Nếu web chạy bằng Docker, nhớ thêm `-e OLLAMA_URL=...` |
| `Model ... is not downloaded` | Chạy `ollama pull qwen3-vl:2b-instruct` |
| Qwen trả lời rất chậm | Lần đầu phải nạp model. Nếu lần nào cũng chậm, chạy `ollama ps` xem có đang dùng CPU không |

## Cho người phát triển

### Kiểm tra code

```bash
pip install -r requirements.txt -r requirements-dev.txt
ruff check .
pytest --cov=app test/
```

Test phần JavaScript cần [Node.js](https://nodejs.org), không có thì tự bỏ qua. Để chỉ thử phần Qwen, xem [`ai-model/ai-model/README.md`](ai-model/ai-model/README.md).

### API

| Địa chỉ | Việc |
|---|---|
| `GET /health` | Trả `{"status": "ok"}` |
| `POST /predict` | Gửi ảnh ở field `file`, Qwen trả `{"label": "plastic"}`. Lỗi 400 nếu file không hợp lệ, 503 nếu Ollama chưa sẵn sàng |

```bash
curl -F "file=@anh.jpg;type=image/jpeg" http://localhost:8000/predict
```

Trên PowerShell, gõ `curl.exe` thay cho `curl`.

### Cấu trúc

| Đường dẫn | Việc |
|---|---|
| `static/index.html` | Giao diện ba tab Photo, Video, Camera |
| `static/ai.js` | Nạp và chạy hai model trong trình duyệt |
| `static/scan.js` | Chọn khung, theo dõi giữ yên, ghép đoạn video |
| `static/model/` | Hai model ONNX, danh sách nhãn và ngưỡng |
| `web.py` | Gắn giao diện vào backend, chạy trên một server |
| `app/` | Backend FastAPI (`/health`, `/predict`) |
| `ai-model/ai-model/` | Phần Qwen: gọi Ollama, prompt, ảnh mẫu |
| `ai-model/cnn/` | Code train hai model trình duyệt |
| `test/` | Test Python và JavaScript |
| `.github/workflows/` | CI (lint, test, build Docker) và CD |

### Triển khai

Khi `main` có thay đổi và CI xanh, CD tự deploy lên Render. Ở đó không có Ollama nên chỉ nút hỏi Qwen báo lỗi.

## Giới thiệu dự án

**Vấn đề.** Phân loại rác ngay từ đầu giúp việc tái chế hiệu quả hơn, nhưng nhiều người không chắc một món đồ thuộc loại nào nên bỏ nhầm hoặc bỏ chung. Tra cứu bằng chữ cũng bất tiện, vì phải biết tên và chất liệu của món đồ.

**Giải pháp.** Người dùng chỉ cần đưa ảnh, video hoặc camera vào món đồ, ứng dụng cho biết chất liệu của nó.

**Người dùng mục tiêu.** Hộ gia đình muốn bỏ rác đúng thùng, học sinh và sinh viên cần tra cứu nhanh, người mới tập phân loại rác.

**Phạm vi.** Mỗi lần đọc một món đồ và trả về đúng một trong sáu nhãn. Không có tài khoản, không lưu lịch sử.

## Giấy phép

[AGPL-3.0](LICENSE), vì dự án dùng [Ultralytics YOLO26](https://github.com/ultralytics/ultralytics). Các bộ dữ liệu có giấy phép riêng, nguồn ghi ở [`ai-model/cnn/README.md`](ai-model/cnn/README.md).
