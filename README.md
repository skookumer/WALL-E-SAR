#!/usr/bin/env bash
# Run with the codebots env active and internet available.
set -euo pipefail

MODELS="$HOME/git/WALL-E-SAR/models"
mkdir -p "$MODELS/laya-onnx" "$MODELS/yolo"

# 1. Runtime packages (ONNX Runtime plus helpers for Laya)
pip install onnxruntime huggingface_hub tokenizers numpy

# 2. Laya (unofficial ONNX conversion, roughly 850 MB)
if [ ! -f "$MODELS/laya-onnx/model.onnx" ]; then
  python -c "from huggingface_hub import snapshot_download; \
snapshot_download('inferenceprince/laya-onnx', local_dir='$MODELS/laya-onnx')"
fi

# 3. YOLOv8s: export to ONNX, plus the COCO class names
pip install ultralytics onnx onnxslim
if [ ! -f "$MODELS/yolo/yolov8s.onnx" ]; then
  cd "$MODELS/yolo"
  python - << 'EOF'
import json
from ultralytics import YOLO
m = YOLO("yolov8s.pt")
m.export(format="onnx", imgsz=640, opset=12, simplify=True)
json.dump([m.names[i] for i in range(len(m.names))], open("coco_names.json", "w"))
EOF
fi

# 4. Smoke test: both models should load
python - << EOF
import onnxruntime as ort
for name, path in [("laya", "$MODELS/laya-onnx/model.onnx"),
                   ("yolo", "$MODELS/yolo/yolov8s.onnx")]:
    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    print(name, "loaded; inputs:", [i.name for i in s.get_inputs()])
EOF

# 5. Checksums, so the Pi's copies can be verified against these
cd "$MODELS"
find . -type f \( -name '*.onnx' -o -name '*.data' \) -exec sha256sum {} + > checksums.txt
echo "Done. Models are in $MODELS"