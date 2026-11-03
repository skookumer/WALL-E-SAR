#only for testing

import threading
import time

import cv2

class WebcamSource:
    def __init__(self, index=0, width=1280, height=720, max_hz=10, quality=80, show_detections=False):
        self.cap = cv2.VideoCapture(index, cv2.CAP_V4L2)       # V4L2 is the Linux backend
        if not self.cap.isOpened():
            raise RuntimeError(f"could not open webcam {index}")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))   # more fps over USB
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.min_dt = 1.0 / max_hz
        self.quality = quality
        self.last_stamp = None
        self._latest = None                 # (stamp, frame)
        self._seen = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.show_detections = show_detections
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self):
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            if ok:
                with self._lock:
                    self._latest = (time.time(), frame)
            else:
                time.sleep(0.05)

    def get(self):
        """Newest unseen frame as JPEG bytes, or None if there isn't a new one yet."""
        with self._lock:
            latest = self._latest
        if latest is None or latest[0] == self._seen:
            return None
        self._seen = self.last_stamp = latest[0]
        ok, buf = cv2.imencode(".jpg", latest[1], [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        return buf.tobytes() if ok else None

    def close(self):
        self._stop.set()
        self.cap.release()

    def send(self, cmd, params=None):
        params = params or {}
        if cmd == "detections":
            if self.show_detections:
                print(f"[to jetson log] detections: {[i['label'] for i in params.get('items', [])]}")
        elif cmd == "vlm":
            print(f"[to jetson log] vlm_{params.get('kind')}: {params.get('text')}")
        elif cmd == "describe":
            print(f"[to jetson log] describe_request from {params.get('from')}")
        else:
            print(f"[to jetson] {cmd} {params}")      # real commands (halt, resume, ...)
        return True