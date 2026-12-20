# Object Teacher — 15-Class Image Classifier (NVIDIA TAO C-RADIOv2-L ONNX)

Fine-tuned 15-class image classification model trained with NVIDIA TAO Toolkit 6.0.0 (`classification_pyt`) on `c_radio_v2_vit_large_patch16` (2-stage fine-tuning + EMA Model Soup).

## Metrics (Pure Unaugmented Originals, Zero Leakage)
- **Validation (n = 1,950)**: 98.31% Top-1 | 99.85% Top-3 | 98.38% Macro-F1 | 0.9940 mAP
- **Test (n = 1,949)**: 97.59% Top-1 | 99.79% Top-3 | 97.35% Macro-F1 | 0.9933 mAP

## Preprocessing
- Resize RGB image to `224x224` (bilinear)
- Scale to `[0, 1]`, normalize with mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`
- Layout: `NCHW`, `FP32`, input name `input`, output name `output` (15 logits in `classes.txt` order)

## Triton Serving
Copy `model.onnx` into `triton/visual_language/1/model.onnx` alongside `triton/visual_language/config.pbtxt`.

## License & Attribution
- Base backbone weights: `nvidia/C-RADIOv2-L` (NVIDIA Open Model License — see https://huggingface.co/nvidia/C-RADIOv2-L).
- No raw training/validation/test images are included in this release archive.
