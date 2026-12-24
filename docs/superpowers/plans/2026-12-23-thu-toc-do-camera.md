# Kế hoạch bước 0 và 1: lưu bản cũ, thử tốc độ camera

**Mục tiêu:** biết điện thoại thật chạy được model tìm vật nhanh cỡ nào, trước khi bỏ công train.

**Cách làm:** một trang riêng `/camera-test.html` chạy YOLO26n (tìm vật) và YOLO26n-cls (đóng thế Model 2) bằng ONNX Runtime Web. Logic khung và giữ yên nằm trong `static/scan.js` để trang chính dùng lại.

**Ràng buộc**
- Không sửa backend, `/predict`, prompt, Dockerfile, `index.html`.
- Giữ yên khoảng 1 giây, đọc 5 hình liên tiếp, mục tiêu Model 1 đạt ít nhất 5 khung hình/giây.
- Khung hình không rời điện thoại.

**Dễ sai khi dùng thật (mỗi dòng có test hoặc xử lý trong trang)**
- Tay hơi rung: vẫn tính là giữ yên.
- Model mất dấu vật trong chốc lát: không chạy lại từ đầu.
- Lia sang vật khác: xóa kết quả cũ.
- Mở bằng HTTP hoặc từ chối camera: báo rõ lý do.
- Máy không có WebGPU: tự dùng WASM.

## Việc 0: lưu bản cũ
- [ ] Tag `v1-qwen` tại `main` (commit `23eef9d`).
- [ ] Đưa `branch-của-Thắng` lên ngang `main`.

## Việc 1: `static/scan.js`
- `letterbox(w, h, size) -> {scale, dx, dy}`
- `toBoxes(data, count, lb, w, h, minScore) -> [{x1, y1, x2, y2, score, cls}]`
- `pickCentral(boxes, w, h, current) -> box | null`
- `iou(a, b) -> number`
- `class HoldTracker { update(box, now) -> {state: "none"|"holding"|"scan"|"locked", progress, box} }`
- [x] Test `test/scan.test.js`, gọi từ `test/test_scan_js.py` để CI hiện có tự chạy.

## Việc 2: `static/camera-test.html`
- [x] Camera sau, khung mảnh cho mọi vật, khung đậm cho vật ở giữa, thanh giữ yên, kết quả.
- [x] Nút "Đo tốc độ": WebGPU và WASM, cỡ ảnh 320/416/640, in bảng để chép.
- [x] Kiểm tra bằng Chrome với camera giả phát ảnh thật.

## Việc 3: đo trên điện thoại
- [ ] Chọn cỡ ảnh và backend cho bản chính. Dưới 5 khung hình/giây ở mọi cấu hình thì đổi model.
