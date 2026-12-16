"""Build a TensorRT engine (FP16) from the TAO ONNX export, inside NVIDIA's TensorRT container.
Run on the GPU machine (Linux, Docker + NVIDIA Container Toolkit):

  export NV_TAG=24.08-py3          # SAME tag as Triton in server/docker-compose.yml
  python3 ml/scripts/export_engine.py --name run2
"""
import argparse
import os
import subprocess
import sys

import onnxruntime as ort

from common import RESULTS, ROOT

TAG = os.getenv("NV_TAG", "24.08-py3")
IMAGE = f"nvcr.io/nvidia/tensorrt:{TAG}"
MODEL = "visual_language"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="run1", help="training run whose model.onnx to use")
    ap.add_argument("--int8", action="store_true", help="NOT ready: INT8 needs calibration data")
    args = ap.parse_args()
    if args.int8:
        sys.exit("INT8 needs a calibration dataset: ask the consultant, or stay with FP16.")

    onnx_file = RESULTS / args.name / "model.onnx"
    if not onnx_file.exists():
        sys.exit(f"{onnx_file} not found. Run: python ml/scripts/train.py export --name {args.name}")
    plan = ROOT / "server" / "model_repository" / MODEL / "1" / "model.plan"
    plan.parent.mkdir(parents=True, exist_ok=True)

    inp = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"]).get_inputs()[0]
    dynamic = not isinstance(inp.shape[0], int)

    cmd = ["docker", "run", "--rm", "--gpus", "all", "-v", f"{ROOT}:/work", IMAGE,
           "trtexec", f"--onnx=/work/ml/results/{args.name}/model.onnx",
           f"--saveEngine=/work/server/model_repository/{MODEL}/1/model.plan", "--fp16"]
    if dynamic:
        rest = "x".join(str(d) for d in inp.shape[1:])
        cmd += [f"--minShapes={inp.name}:1x{rest}", f"--optShapes={inp.name}:4x{rest}",
                f"--maxShapes={inp.name}:8x{rest}"]
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)
    print("Engine written to", plan)


if __name__ == "__main__":
    main()
