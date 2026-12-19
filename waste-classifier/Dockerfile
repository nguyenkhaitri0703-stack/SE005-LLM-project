FROM python:3.12-slim
WORKDIR /app
# Cài thư viện trước để Docker dùng lại lớp này khi chỉ sửa code
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py classifier.py run_tests.py prompt.txt ./
ENV GRADIO_SERVER_NAME=0.0.0.0 GRADIO_SERVER_PORT=7860
EXPOSE 7860
CMD ["python", "app.py"]
