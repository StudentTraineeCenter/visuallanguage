"""Visual Language API.

  phone app --photo--> POST /predict --> model --> class key + word in the chosen language

BACKEND (environment variable):
  triton   production: NVIDIA Triton Inference Server on the GPU machine (default)
  onnx     any computer, CPU only (needs onnxruntime and ONNX_PATH)
  fake     development: no model needed, returns repeatable fake answers

The uploaded photo is processed in memory and never written to disk.
"""
import hashlib
import io
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError

HERE = Path(__file__).parent
BACKEND = os.getenv("BACKEND", "triton")
TRITON_URL = os.getenv("TRITON_URL", "localhost:8000")
ONNX_PATH = os.getenv("ONNX_PATH", str(HERE / "model.onnx"))
DICT_PATH = Path(os.getenv("DICTIONARY_PATH", str(HERE.parent.parent / "assets" / "dictionary.json")))
MIN_CONFIDENCE = float(os.getenv("MIN_CONFIDENCE", "0.5"))   # below this the answer is "uncertain"
API_KEY = os.getenv("API_KEY", "")                           # empty = no key required
MAX_UPLOAD_MB = 10

if BACKEND not in ("triton", "onnx", "fake"):
    raise RuntimeError(f"BACKEND must be triton, onnx or fake (got '{BACKEND}')")

DICTIONARY = json.loads(DICT_PATH.read_text(encoding="utf-8"))
LANGUAGES, WORDS = DICTIONARY["languages"], DICTIONARY["words"]

META_PATH = HERE / "model_meta.json"              # written by ml/scripts/make_triton_repo.py
if META_PATH.exists():
    META = json.loads(META_PATH.read_text(encoding="utf-8"))
elif BACKEND == "fake":
    META = {"model": "visual_language", "size": 224, "classes": sorted(WORDS),
            "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}
else:
    raise RuntimeError("model_meta.json missing: run ml/scripts/make_triton_repo.py first")
CLASSES = META["classes"]

missing = [c for c in CLASSES if c not in WORDS]
if missing:
    raise RuntimeError(f"Classes without translations in the dictionary: {missing}")

app = FastAPI(title="Visual Language API", version="1.0")


def check_key(x_api_key: str = Header(default="")):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(401, "Missing or wrong X-API-Key header")


# ---------- photo -> numbers ----------
def preprocess(raw, nchw=True):
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")   # fixes phone rotation
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "Could not read the image (send a JPG or PNG)")
    img = img.resize((META["size"], META["size"]), Image.Resampling.BILINEAR)
    x = np.asarray(img, np.float32) / 255.0
    x = (x - np.array(META["mean"], np.float32)) / np.array(META["std"], np.float32)
    if nchw:
        x = x.transpose(2, 0, 1)
    return x[None].astype(np.float32)


def to_probs(out):
    p = np.asarray(out, dtype=np.float64).reshape(-1)
    if p.min() < 0 or not np.isclose(p.sum(), 1.0, atol=1e-3):      # logits -> probabilities
        e = np.exp(p - p.max())
        p = e / e.sum()
    return p


# ---------- the three backends ----------
def fake_predict(raw):
    preprocess(raw)                                                  # still rejects non-images
    seed = int(hashlib.md5(raw).hexdigest()[:8], 16)                 # same photo -> same answer
    return np.random.RandomState(seed).dirichlet(np.full(len(CLASSES), 0.3))


@lru_cache(maxsize=1)
def onnx_session():
    import onnxruntime as ort
    return ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])


def onnx_predict(raw):
    sess = onnx_session()
    inp = sess.get_inputs()[0]
    x = preprocess(raw, nchw=len(inp.shape) == 4 and inp.shape[1] == 3)
    return sess.run(None, {inp.name: x})[0][0]


@lru_cache(maxsize=1)
def triton_client():
    import tritonclient.http as httpclient
    return httpclient.InferenceServerClient(url=TRITON_URL)


@lru_cache(maxsize=1)
def triton_io():
    md = triton_client().get_model_metadata(META["model"])
    i, o = md["inputs"][0], md["outputs"][0]
    return {"inp": i["name"], "out": o["name"],
            "nchw": len(i["shape"]) == 4 and int(i["shape"][1]) == 3}


def triton_predict(raw):
    import tritonclient.http as httpclient
    info = triton_io()
    x = preprocess(raw, info["nchw"])
    inp = httpclient.InferInput(info["inp"], list(x.shape), "FP32")
    inp.set_data_from_numpy(x)
    result = triton_client().infer(META["model"], [inp],
                                   outputs=[httpclient.InferRequestedOutput(info["out"])])
    return result.as_numpy(info["out"])[0]


def run_model(raw):
    try:
        if BACKEND == "fake":
            out = fake_predict(raw)
        elif BACKEND == "onnx":
            out = onnx_predict(raw)
        else:
            out = triton_predict(raw)
    except HTTPException:
        raise                                                        # e.g. unreadable image (400)
    except Exception as e:
        raise HTTPException(503, f"Model backend not available ({type(e).__name__})")
    return to_probs(out)


# ---------- answers ----------
def describe(label, lang, confidence):
    entry = WORDS[label].get(lang) or WORDS[label]["en"]             # fall back to English
    return {"label": label, "confidence": round(float(confidence), 4),
            "text": entry["text"], "roman": entry.get("roman")}


@app.get("/")
def root():
    return {"service": "Visual Language API", "docs": "/docs", "health": "/health"}


@app.get("/health")
def health():
    ready = True
    if BACKEND == "triton":
        try:
            ready = bool(triton_client().is_model_ready(META["model"]))
        except Exception:
            ready = False
    return {"status": "ok" if ready else "model_not_ready", "backend": BACKEND,
            "classes": len(CLASSES), "dictionary_version": DICTIONARY["version"]}


@app.get("/languages", dependencies=[Depends(check_key)])
def languages():
    return [{"code": code, **info} for code, info in LANGUAGES.items()]


@app.get("/dictionary", dependencies=[Depends(check_key)])
def dictionary():
    return DICTIONARY


@app.post("/predict", dependencies=[Depends(check_key)])
def predict(file: UploadFile = File(...), lang: str = Query("en"), top_k: int = Query(3, ge=1, le=10)):
    if lang not in LANGUAGES:
        raise HTTPException(400, f"Unknown lang '{lang}'. Supported: {sorted(LANGUAGES)}")
    raw = file.file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"Image larger than {MAX_UPLOAD_MB} MB")

    probs = run_model(raw)                                           # the photo is never saved to disk
    top = []
    for i in np.argsort(probs)[::-1][:top_k]:
        top.append(describe(CLASSES[int(i)], lang, probs[int(i)]))

    best = top[0]
    return {
        "status": "ok" if best["confidence"] >= MIN_CONFIDENCE else "uncertain",
        "lang": lang,
        "tts": LANGUAGES[lang]["tts"],
        "label": best["label"],
        "confidence": best["confidence"],
        "word": {"text": best["text"], "roman": best["roman"]},
        "top": top,
        "dictionary_version": DICTIONARY["version"],
    }
