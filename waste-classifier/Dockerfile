FROM python:3.12-slim
WORKDIR /app

# Cài thư viện trước để lần build sau nhanh hơn (Docker nhớ lại bước này)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Chép toàn bộ code: app.py, model.py, web.py, static/
COPY . .

EXPOSE 8000
CMD ["uvicorn", "web:app", "--host", "0.0.0.0", "--port", "8000"]
