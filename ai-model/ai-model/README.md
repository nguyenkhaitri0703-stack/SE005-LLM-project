# ai-model — phần AI và model (Người 2)

Phân loại 1 ảnh rác thành 1 nhãn bằng model `qwen3-vl:2b-instruct` chạy qua Ollama.
Gói này **độc lập**: không dính tới giao diện hay backend, nên ghép vào repo nào cũng được.

| File | Việc của nó |
|---|---|
| `classifier.py` | Hàm `classify(path)`: xử lý ảnh, gọi Ollama, chuẩn hóa nhãn |
| `prompt.txt` | Prompt v5 (đã thử 6/6). Sửa prompt chỉ cần sửa file này |
| `smoke_test.py` | Chạy thử model trên ảnh thật, in kết quả, ghi `results/last_run.csv` |
| `tests/test_classifier.py` | Test offline (không cần Ollama, không cần ảnh) |
| `tests/cases.csv`, `tests/images/` | 6 ảnh mẫu (metal, plastic, paper, organic, not_waste, unknown) và nhãn đúng |
| `Dockerfile`, `compose.yaml`, `compose.gpu.yaml` | Chạy mọi thứ bằng Docker |

## 1. Chạy bằng Docker

```bash
docker compose run --build --rm ai-model
docker compose down        # xong thì tắt Ollama
# có GPU NVIDIA (RTX 4050...):
docker compose -f compose.yaml -f compose.gpu.yaml run --build --rm ai-model
docker compose -f compose.yaml -f compose.gpu.yaml down
```

(Không dùng `up --abort-on-container-exit`: container `pull` tắt sau khi tải xong model sẽ kéo sập cả hệ thống.)

Compose chạy lần lượt: `ollama` (server) → `pull` (tải model, chỉ lần đầu, vài GB) → `ai-model` (chạy thử).

- Mặc định chạy 6 ảnh mẫu trong `tests/images/`. Muốn thêm ảnh: bỏ vào `tests/images/`, thêm 1 dòng vào `tests/cases.csv` dạng `images/chai_nhua.jpg,PLASTIC`, chạy lại. Kết quả nằm ở `results/last_run.csv`.
- **Nếu báo cổng 11434 đã bị dùng**: Ollama Desktop đang chạy trên Windows. Tắt nó, hoặc chạy `OLLAMA_PORT=11435 docker compose run --build --rm ai-model` (PowerShell: `$env:OLLAMA_PORT=11435`).

## 2. Chạy không cần Docker

```bash
ollama pull qwen3-vl:2b-instruct
pip install -r requirements.txt
python tests/test_classifier.py        # test offline
python smoke_test.py anh1.jpg anh2.png # in nhãn từng ảnh
```

## 3. Ghép vào repo của các bạn khác

1. Chép `classifier.py` và `prompt.txt` vào cùng thư mục với `app.py` (hai file phải nằm cạnh nhau). Thêm `requests` và `Pillow` vào `requirements.txt` của họ.
2. Gọi trong backend / Gradio:

```python
from classifier import classify

try:
    label, raw, request = classify(image_path)   # image_path: đường dẫn file (Gradio: type="filepath")
except RuntimeError as e:
    message = str(e)                              # đã là câu dễ hiểu, hiện thẳng cho người dùng
```

3. Trong `compose.yaml` của nhóm, service `app` cần: `OLLAMA_URL=http://ollama:11434`, `MODEL=qwen3-vl:2b-instruct`, và mount `./prompt.txt:/app/prompt.txt` (sửa đường dẫn cho khớp). Service `ollama` giữ nguyên; nếu chưa có model thì chạy một lần: `docker compose exec ollama ollama pull qwen3-vl:2b-instruct`.

**Hợp đồng giữ nguyên để không vỡ code của người khác:**
- `classify(path)` luôn trả `(label, raw, request)`.
- `label` là một trong `PAPER, PLASTIC, METAL, ORGANIC, NOT_WASTE, UNKNOWN`, hoặc `INVALID` nếu model trả linh tinh.
- Mọi lỗi kết nối / thiếu model / quá giờ đều là `RuntimeError`.
- Đổi model hay địa chỉ Ollama bằng biến môi trường `MODEL`, `OLLAMA_URL`, không sửa code.
