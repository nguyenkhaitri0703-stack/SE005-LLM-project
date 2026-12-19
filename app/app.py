from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.model import classify_waste

app = FastAPI(title="Waste Classification")

# Cho phép trang web (Người 3) gọi API từ origin khác khi chạy local
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=400, detail="file must be a jpg, png or webp image")
    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="image must not be empty")
    try:
        label = classify_waste(image_bytes)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail="model error") from exc
    return {"label": label}

