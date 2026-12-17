# Phân loại rác bằng AI

Trang web nhỏ: chọn ảnh rác → xem trước → bấm "Phân loại" → nhận kết quả
(`paper` = Giấy, `plastic` = Nhựa, `metal` = Kim loại).

## Cấu trúc

```
app.py            Backend FastAPI (/health, /predict)
model.py          Hàm classify_waste(image_bytes) -> "paper" | "plastic" | "metal"
web.py            Gắn trang web vào backend để chạy chung 1 server
static/index.html Giao diện web
requirements.txt  Danh sách thư viện Python
Dockerfile        Công thức đóng gói
```

## Chạy bằng Docker

Cần cài sẵn Docker Desktop và đang mở. Mở PowerShell **trong thư mục có Dockerfile**:

```
docker build -t waste-classifier .
docker run --rm -d --name waste-demo -p 127.0.0.1:8000:8000 waste-classifier
```

Mở trình duyệt: http://localhost:8000/

Kiểm tra container đang chạy: `docker ps`
Xem log khi lỗi: `docker logs waste-demo`
Dừng: `docker stop waste-demo`

## Chạy không cần Docker (để phát triển)

```
pip install -r requirements.txt
uvicorn web:app --reload
```

## Lỗi thường gặp

| Triệu chứng | Cách xử lý |
|---|---|
| `Can't connect to Docker` | Mở Docker Desktop, đợi engine khởi động rồi thử lại |
| Cổng 8000 đang bận | Đổi lệnh run thành `-p 127.0.0.1:8001:8000` và mở http://localhost:8001/ |
| `docker ps` không thấy `waste-demo` | Bỏ `-d` khỏi lệnh run để xem lỗi, hoặc `docker logs waste-demo` |
| Trang báo "Không kết nối được máy chủ" | Container chưa chạy hoặc đã dừng |
