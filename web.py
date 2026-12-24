"""Chạy backend + trang web cùng nhau trong 1 server.

Lấy app FastAPI của backend (app.py) rồi gắn thêm thư mục static/ ở địa chỉ "/".
Các đường /health và /predict vẫn hoạt động bình thường vì được khai báo trước.
Không cần sửa app.py.
"""
from pathlib import Path

from fastapi.staticfiles import StaticFiles

from app.app import app


class FreshFiles(StaticFiles):
    """Trình duyệt phải hỏi lại máy chủ trước khi dùng file đã lưu, để không chạy lẫn code cũ với code mới."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


app.mount(
    "/",
    FreshFiles(directory=Path(__file__).parent / "static", html=True),
    name="static",
)
