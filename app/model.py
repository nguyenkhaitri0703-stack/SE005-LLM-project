def classify_waste(image_bytes: bytes) -> str:
    """Phân loại rác từ một tấm ảnh.

    Nhận nội dung ảnh (bytes), trả về đúng 1 trong 3 chuỗi:
    "paper", "plastic", "metal".

    TODO (Người 2): thay phần dưới bằng code gọi model nhìn ảnh thật
    (VLM + prompt). Giữ nguyên tên hàm, tham số và kiểu trả về
    để backend (app.py) không phải sửa.
    """
    return "plastic"  # kết quả giả để cả nhóm test trước
