"""Şirketlere yönelik kıyafet özellik analiz REST API taslağı (FastAPI)."""

import io
import os
from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from PIL import Image

from src.model import HybridFashionAnalyzer

API_KEY = os.getenv("KIYAFET_API_KEY", "demo-api-key-123")

app = FastAPI(title="Kıyafet Özellik Analiz API", version="1.0.0")
analyzer = HybridFashionAnalyzer(load_supervised=True)


@app.get("/health")
def health():
    """Servis ve model sağlık kontrolü."""
    return {"status": "ok", "supervised_loaded": analyzer.supervised_loaded}


@app.post("/analyze")
async def analyze_clothing(
    file: UploadFile = File(...),
    x_api_key: str = Header(default=""),
):
    """Yüklenen kıyafet görselini analiz edip yapılandırılmış JSON özellikleri döndürür."""
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Geçersiz veya eksik API anahtarı (X-API-Key).")

    raw = await file.read()
    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Geçerli bir görsel dosyası yükleyin.")

    res = analyzer.analyze(img)
    cv = res["cv_analysis"]

    return {
        "dosya": file.filename,
        "ozet": res["summary_tr"],
        "etiketler": res["tags_tr"],
        "ozellikler": {k: v for k, v in res["headline_attributes"].items() if k != "mevsim"},
        "baskin_renkler": cv["dominant_colors"],
        "doku_analizi": cv["texture_metrics"],
    }
