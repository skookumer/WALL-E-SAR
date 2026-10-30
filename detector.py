# yolo.py
import contextlib
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models" / "yolo"


class YoloDetector:
    """YoloDetector() picks its own backend:
       Hailo if hailo_platform imports AND a .hef is in models/yolo, otherwise the .onnx on CPU.
       detect(jpeg_bytes) -> [{"cls", "conf", "box": (x1, y1, x2, y2) normalized 0-1}]"""

    def __init__(self, names=MODEL_DIR / "coco_names.json", conf=0.35, iou=0.5, threads=4):
        self.names = json.load(open(names))
        self.conf, self.iou = conf, iou
        self.W = self.H = 640
        self._first = True

        hef = self._find_hef()
        if hef:
            self.backend, self.model_path = "hailo", hef
            self._init_hailo()
        else:
            self.backend, self.model_path = "onnx", MODEL_DIR / "yolov8s.onnx"
            self._init_onnx(threads)
        print(f"[yolo] backend: {self.backend} ({self.model_path.name})")

    # ---------- backend selection ----------
    @staticmethod
    def _find_hef():
        hefs = sorted(MODEL_DIR.glob("*.hef"))
        try:
            import hailo_platform  # noqa: F401  (only installed on the Pi)
        except ImportError:
            return None
        if not hefs:
            print("[yolo] Hailo runtime found but no .hef in models/yolo; using CPU instead")
            return None
        return hefs[0]

    # ---------- setup ----------
    def _init_onnx(self, threads):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self._sess = ort.InferenceSession(str(self.model_path), so,
                                          providers=["CPUExecutionProvider"])
        self._inp = self._sess.get_inputs()[0].name

    def _init_hailo(self):
        from hailo_platform import VDevice, HailoSchedulingAlgorithm, FormatType
        params = VDevice.create_params()
        params.scheduling_algorithm = HailoSchedulingAlgorithm.ROUND_ROBIN
        self._stack = contextlib.ExitStack()           # keeps the device open until close()
        vdevice = self._stack.enter_context(VDevice(params))
        model = vdevice.create_infer_model(str(self.model_path))
        model.input().set_format_type(FormatType.UINT8)
        model.output().set_format_type(FormatType.FLOAT32)
        self._cfg = self._stack.enter_context(model.configure())
        self.H, self.W, _ = model.input().shape
        self._out_buf = np.empty(model.output().shape, dtype=np.float32)

    def close(self):
        if self.backend == "hailo":
            self._stack.close()

    # ---------- backend-specific inference: returns (cls_id, conf, x1, y1, x2, y2) in letterboxed pixels ----------
    def _run_onnx(self, rgb):
        x = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None]).astype(np.float32) / 255.0
        out = self._sess.run(None, {self._inp: x})[0][0].T          # (8400, 84)
        if out.shape[1] != 4 + len(self.names):
            raise ValueError(f"model outputs {out.shape[1] - 4} classes but names file has {len(self.names)}")
        scores = out[:, 4:]
        cls = scores.argmax(1)
        conf = scores[np.arange(len(cls)), cls]
        keep = conf > self.conf
        out, cls, conf = out[keep], cls[keep], conf[keep]
        if len(out) == 0:
            return []
        cx, cy, w, h = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
        x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        boxes = [[float(a), float(b), float(c - a), float(d - b)] for a, b, c, d in zip(x1, y1, x2, y2)]
        idx = cv2.dnn.NMSBoxes(boxes, conf.tolist(), self.conf, self.iou)
        return [(int(cls[i]), float(conf[i]), float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i]))
                for i in np.array(idx).flatten()]

    def _per_class(self, raw):
        if isinstance(raw, (list, tuple)):                           # list of (n, 5) arrays, one per class
            return [np.asarray(a).reshape(-1, 5) for a in raw]
        flat, i, out = np.asarray(raw).ravel(), 0, []                # or a flat packed buffer
        for _ in range(len(self.names)):
            n = int(flat[i]); i += 1
            out.append(flat[i:i + n * 5].reshape(n, 5)); i += n * 5
        return out

    def _run_hailo(self, rgb):
        bindings = self._cfg.create_bindings()
        bindings.input().set_buffer(rgb)
        bindings.output().set_buffer(self._out_buf)
        self._cfg.run([bindings], 5000)
        raw = bindings.output().get_buffer()
        if self._first:                                              # check this on the first Pi run
            print("[yolo] hailo output:", type(raw),
                  getattr(raw, "shape", None) or (len(raw) if hasattr(raw, "__len__") else ""))
        dets = []
        for cls_id, arr in enumerate(self._per_class(raw)):
            for ymin, xmin, ymax, xmax, score in arr:                # normalized to the model input
                if score >= self.conf:
                    dets.append((cls_id, float(score), xmin * self.W, ymin * self.H,
                                 xmax * self.W, ymax * self.H))
        return dets

    # ---------- shared ----------
    def detect(self, jpeg_bytes):
        img = cv2.imdecode(np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_COLOR)
        oh, ow = img.shape[:2]

        r = min(self.W / ow, self.H / oh)                            # letterbox to the model's input size
        nw, nh = round(ow * r), round(oh * r)
        left, top = (self.W - nw) // 2, (self.H - nh) // 2
        canvas = np.full((self.H, self.W, 3), 114, np.uint8)
        canvas[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh))
        rgb = np.ascontiguousarray(canvas[:, :, ::-1])               # BGR -> RGB

        raw = self._run_hailo(rgb) if self.backend == "hailo" else self._run_onnx(rgb)
        self._first = False

        results = []
        for cls_id, conf, x1, y1, x2, y2 in raw:                     # undo the letterbox, normalize to the original image
            box = ((x1 - left) / r / ow, (y1 - top) / r / oh, (x2 - left) / r / ow, (y2 - top) / r / oh)
            results.append({"cls": self.names[cls_id], "conf": conf,
                            "box": tuple(float(np.clip(v, 0, 1)) for v in box)})
        return results