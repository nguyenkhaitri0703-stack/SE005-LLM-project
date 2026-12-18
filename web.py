"""Chạy backend + trang web cùng nhau trong 1 server.

Lấy app FastAPI của backend (app.py) rồi gắn thêm thư mục static/ ở địa chỉ "/".
Các đường /health và /predict vẫn hoạt động bình thường vì được khai báo trước.
Không cần sửa app.py.
"""
from pathlib import Path

from fastapi.staticfiles import StaticFiles

from app.app import app

app.mount(
    "/",
    StaticFiles(directory=Path(__file__).parent / "static", html=True),
    name="static",
)
