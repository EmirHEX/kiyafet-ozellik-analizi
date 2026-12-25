"""Şirketlere yönelik kıyafet özellik analiz REST API servisi (FastAPI)."""

import io
import os
import time
from typing import List

from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from src.model import HybridFashionAnalyzer

API_KEY = os.getenv("KIYAFET_API_KEY", "demo-api-key-123")
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB

app = FastAPI(title="Kıyafet Özellik Analiz API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
analyzer = HybridFashionAnalyzer(load_supervised=True)


def _check_key(x_api_key: str):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Geçersiz veya eksik API anahtarı (X-API-Key).")


def _format_result(filename: str, img: Image.Image) -> dict:
    t0 = time.perf_counter()
    res = analyzer.analyze(img)
    cv = res["cv_analysis"]
    return {
        "dosya": filename,
        "sure_ms": round((time.perf_counter() - t0) * 1000, 1),
        "ozet": res["summary_tr"],
        "etiketler": res["tags_tr"],
        "ozellikler": {k: v for k, v in res["headline_attributes"].items() if k != "mevsim"},
        "baskin_renkler": cv["dominant_colors"],
        "doku_analizi": cv["texture_metrics"],
    }


async def _read_image(file: UploadFile) -> Image.Image:
    raw = await file.read()
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Dosya boyutu 10 MB sınırını aşıyor.")
    try:
        return Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail=f"Geçersiz görsel dosyası: {file.filename}")


@app.get("/health")
def health():
    """Servis ve model sağlık kontrolü."""
    return {"status": "ok", "version": "1.0.0", "supervised_loaded": analyzer.supervised_loaded}


@app.post("/analyze")
async def analyze_clothing(file: UploadFile = File(...), x_api_key: str = Header(default="")):
    """Tek bir kıyafet görselini analiz edip yapılandırılmış JSON döndürür."""
    _check_key(x_api_key)
    img = await _read_image(file)
    return _format_result(file.filename, img)


@app.post("/analyze/batch")
async def analyze_batch(files: List[UploadFile] = File(...), x_api_key: str = Header(default="")):
    """Birden fazla kıyafet görselini tek istekte analiz edip JSON listesi döndürür."""
    _check_key(x_api_key)
    if len(files) > 20:
        raise HTTPException(status_code=400, detail="Tek istekte en fazla 20 görsel gönderilebilir.")
    results = [_format_result(f.filename, await _read_image(f)) for f in files]
    return {"adet": len(results), "sonuclar": results}
