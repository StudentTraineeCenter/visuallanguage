# Visual Language backend

The phone app sends a photo to the API gateway (port 8080). The gateway prepares the photo,
asks the model (Triton, on the GPU machine) and answers with the object and its name in the
chosen language. Photos are processed in memory and never stored.

## API

| Call | Purpose |
|---|---|
| `POST /predict?lang=el&top_k=3` (form field `file` = JPG/PNG) | recognize the object |
| `GET /languages` | language menu: code, name, native name, TTS locale, review status |
| `GET /dictionary` | the whole translation dictionary (the app can cache it) |
| `GET /health` | is the model loaded |
| `GET /docs` | interactive test page |

`/predict` answer (example):

```json
{ "status": "ok", "lang": "el", "tts": "el-GR", "label": "cup", "confidence": 0.93,
  "word": { "text": "φλιτζάνι", "roman": "flitzáni" },
  "top": [ { "label": "cup", "confidence": 0.93, "text": "φλιτζάνι", "roman": "flitzáni" } ],
  "dictionary_version": "2026-12-08" }
```

`status` is `"uncertain"` when the confidence is below `MIN_CONFIDENCE` (default 0.5).
`label` is the language-independent class key: the app saves this key, not the word.
If `API_KEY` is set, every call except `/health` needs the header `X-API-Key`.

## Run modes (`BACKEND` environment variable)

| Mode | Where | Needs |
|---|---|---|
| `fake` | any computer | nothing: repeatable fake answers for app development |
| `onnx` | any computer (CPU) | `ONNX_PATH` pointing to the exported `model.onnx` |
| `triton` | GPU server | Docker, NVIDIA Container Toolkit, `docker compose up` |

Local test (Windows PowerShell, from the project folder):

    pip install fastapi "uvicorn[standard]" python-multipart pillow numpy
    $env:BACKEND="fake"; $env:DICTIONARY_PATH="assets\dictionary.json"
    uvicorn app:app --app-dir server/gateway --host 0.0.0.0 --port 8080

Then open http://localhost:8080/docs

## Production (GPU server)

    python3 ml/scripts/train.py export --name run2            # ONNX from the TAO training
    export NV_TAG=24.08-py3                                   # same tag for TensorRT and Triton
    python3 ml/scripts/export_engine.py --name run2           # FP16 TensorRT engine
    python3 ml/scripts/make_triton_repo.py --name run2 --format plan
    cd server && docker compose up -d --build
    curl http://localhost:8080/health

## Getting the trained model

The model (`model.onnx`, 1.2 GB) is not stored in git. Download it from this repository's
Releases page (tag `model-v1`) and place it at:

    server/model_repository/visual_language/1/model.onnx

Run it on Windows (CPU) with `server/run_local.ps1`, or on the GPU server with
`docker compose up -d --build` inside `server/`.
Model details and results are in `docs/results/`.
Base weights: nvidia/C-RADIOv2-L (NVIDIA Open Model License).
