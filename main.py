"""API inferensi Tebak Coretan, VERSI SEBELUM perbaikan (untuk demo "kok ngawur?").

Endpoint:
  GET  /health   -> cek layanan hidup dan model termuat
  POST /predict  -> unggah gambar coretan (PNG/JPG), balas 3 tebakan teratas
  GET  /docs     -> dokumentasi interaktif (Swagger) dari FastAPI
"""
import io
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from ai_edge_litert.interpreter import Interpreter

ARTEFAK = Path(__file__).parent / "artefak"
MAX_BYTES = 2 * 1024 * 1024  # 2 MB cukup untuk satu coretan
state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Model dimuat SEKALI saat server menyala, bukan di setiap request.
    # Di server kita pakai model.tflite + runtime LiteRT (~40 MB RAM),
    # karena TensorFlow penuh butuh ~700 MB, lebih dari jatah 512 MB Render gratis.
    interp = Interpreter(model_path=str(ARTEFAK / "model.tflite"))
    interp.allocate_tensors()
    state["model"] = interp
    state["labels"] = json.loads((ARTEFAK / "labels.json").read_text())
    state["spec"] = json.loads((ARTEFAK / "input_spec.json").read_text())
    yield
    state.clear()


app = FastAPI(title="Tebak Coretan API", version="1.0.0", lifespan=lifespan)

# Daftar alamat web yang boleh memanggil API ini, dipisah koma.
# Contoh nilai di dashboard Render: https://tebak-coretan-web.vercel.app,http://localhost:5500
origins = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def preprocess(raw: bytes) -> np.ndarray:
    """Ubah gambar dari kanvas web menjadi input yang sama persis dengan data latih."""
    img = Image.open(io.BytesIO(raw))
    # Latar transparan dianggap putih, seperti kanvas
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img)
    img = img.convert("L")

    # (Babak 2: perbaikan warna dan posisi coretan diketik di sini)

    img = img.resize((28, 28), Image.Resampling.LANCZOS)
    # Normalisasi 0-1 TIDAK di sini: sudah ada di dalam model (layer Rescaling).
    return np.asarray(img, dtype="float32").reshape(1, 28, 28, 1)


def run_model(x: np.ndarray) -> np.ndarray:
    interp = state["model"]
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    interp.set_tensor(inp["index"], x)
    interp.invoke()
    return interp.get_tensor(out["index"])[0]


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_termuat": "model" in state,
        "jumlah_kategori": len(state.get("labels", [])),
    }


@app.get("/")
def root():
    return {"pesan": "Tebak Coretan API. Buka /docs untuk mencoba.", "kategori": state.get("labels", [])}


@app.post("/predict")
async def predict(file: UploadFile = File(..., description="Gambar coretan PNG/JPG")):
    if file.content_type not in ("image/png", "image/jpeg", "image/webp"):
        raise HTTPException(status_code=415, detail="Kirim gambar PNG, JPG, atau WEBP.")
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Berkas kosong.")
    if len(raw) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="Gambar lebih dari 2 MB.")
    try:
        x = preprocess(raw)
    except Exception:
        raise HTTPException(status_code=400, detail="Gambar tidak bisa dibaca.")

    probs = run_model(x)
    top = np.argsort(probs)[::-1][:3]
    return {
        "top3": [{"label": state["labels"][i], "confidence": round(float(probs[i]), 4)} for i in top],
    }
