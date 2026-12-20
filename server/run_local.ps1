# Run the Visual Language API on this laptop with the trained model (CPU).
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
& "$root\.venv-api\Scripts\Activate.ps1"
$env:BACKEND = "onnx"
$env:ONNX_PATH = "$root\server\model_repository\visual_language\1\model.onnx"
$env:DICTIONARY_PATH = "$root\assets\dictionary.json"
Remove-Item Env:MIN_CONFIDENCE -ErrorAction SilentlyContinue
uvicorn app:app --app-dir server/gateway --host 0.0.0.0 --port 8080
