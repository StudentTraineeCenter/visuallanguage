"""Create the Triton model repository (and the gateway's model_meta.json) from a TAO export.

  python ml/scripts/make_triton_repo.py --name run2 --format plan     (TensorRT engine, production)
  python ml/scripts/make_triton_repo.py --name run2 --format onnx     (ONNX, a good first test)

Input : ml/results/<name>/model.onnx   (from: train.py export)
Output: server/model_repository/visual_language/config.pbtxt + 1/model.(plan|onnx)
        server/gateway/model_meta.json   (class order and preprocessing for the API)
"""
import argparse
import json
import shutil
import sys

import onnxruntime as ort

from common import IMG_SIZE, MEAN, RESULTS, ROOT, STD, class_names

MODEL = "visual_language"
REPO = ROOT / "server" / "model_repository" / MODEL
GATEWAY = ROOT / "server" / "gateway"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="run1", help="training run whose model.onnx to use")
    ap.add_argument("--format", choices=["plan", "onnx"], default="plan")
    args = ap.parse_args()

    onnx_file = RESULTS / args.name / "model.onnx"
    if not onnx_file.exists():
        sys.exit(f"{onnx_file} not found. Export first: python ml/scripts/train.py export --name {args.name}")

    sess = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
    inp, out = sess.get_inputs()[0], sess.get_outputs()[0]
    dynamic = not isinstance(inp.shape[0], int)             # batch size can change?

    def dims(shape):
        s = shape[1:] if dynamic else shape
        return ", ".join(str(d) if isinstance(d, int) else "-1" for d in s)

    (REPO / "1").mkdir(parents=True, exist_ok=True)
    if args.format == "onnx":
        shutil.copy(onnx_file, REPO / "1" / "model.onnx")
        platform = "onnxruntime_onnx"
    else:
        if not (REPO / "1" / "model.plan").exists():
            sys.exit(f"model.plan missing. Run: python ml/scripts/export_engine.py --name {args.name}")
        platform = "tensorrt_plan"

    config = f'''name: "{MODEL}"
platform: "{platform}"
max_batch_size: {8 if dynamic else 0}
input [
  {{ name: "{inp.name}" data_type: TYPE_FP32 dims: [ {dims(inp.shape)} ] }}
]
output [
  {{ name: "{out.name}" data_type: TYPE_FP32 dims: [ {dims(out.shape)} ] }}
]
'''
    (REPO / "config.pbtxt").write_text(config, encoding="utf-8")

    GATEWAY.mkdir(parents=True, exist_ok=True)
    (GATEWAY / "model_meta.json").write_text(json.dumps({
        "model": MODEL, "size": IMG_SIZE, "mean": list(MEAN), "std": list(STD),
        "classes": class_names(),
    }, indent=2), encoding="utf-8")
    print(f"Triton repository ready: {REPO}  (platform: {platform}, input: {inp.name} {inp.shape}, "
          f"output: {out.name} {out.shape})")


if __name__ == "__main__":
    main()
