FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY classifier.py prompt.txt smoke_test.py ./
CMD ["python", "smoke_test.py"]
