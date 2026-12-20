FROM python:3.11-slim

WORKDIR /code

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY ai-model/ai-model/classifier.py ai-model/ai-model/prompt.txt ./ai-model/ai-model/
COPY web.py .
COPY static ./static

ENV PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "uvicorn web:app --host 0.0.0.0 --port ${PORT}"]