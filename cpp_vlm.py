import base64
import threading
import time

import cv2
import numpy as np
import requests

import collections
from difflib import SequenceMatcher

class VLM:
    def __init__(self, url="http://127.0.0.1:8080", max_tokens=30, image_px=384, timeout=90, verbose=True, max_cap=50):
        self.url = url.rstrip("/")
        self.max_tokens = max_tokens
        self.image_px = image_px            # longest side sent to the model
        self.timeout = timeout              # generous: the Pi may take many seconds
        self.session = requests.Session()
        self._lock = threading.Lock()       # one VLM job at a time
        self.verbose = verbose
        self.n_added = 0
        self.captions = collections.deque(maxlen=max_cap)
        self._cap_lock = threading.Lock()

    def healthy(self) -> bool:
        try:
            return self.session.get(f"{self.url}/health", timeout=2).ok
        except requests.RequestException:
            return False

    def _prep(self, jpeg_bytes) -> str:
        img = cv2.imdecode(np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        r = self.image_px / max(h, w)
        if r < 1:
            img = cv2.resize(img, (round(w * r), round(h * r)), interpolation=cv2.INTER_AREA)
        _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return base64.b64encode(buf.tobytes()).decode()

    def ask(self, jpeg_bytes, prompt, max_tokens=None):
        """Returns the model's text, or None if the request failed.
        jpeg_bytes=None sends a text-only request."""
        content = [{"type": "text", "text": prompt}]
        if jpeg_bytes is not None:
            content.append({"type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{self._prep(jpeg_bytes)}"}})
        payload = {
            "messages": [{"role": "user", "content": content}],
            "max_tokens": max_tokens or self.max_tokens,
            "temperature": 0,
        }
        with self._lock:
            t = time.perf_counter()
            try:
                r = self.session.post(f"{self.url}/v1/chat/completions",
                                      json=payload, timeout=self.timeout)
                r.raise_for_status()
                text = r.json()["choices"][0]["message"]["content"].strip()
            except (requests.RequestException, KeyError, ValueError) as e:
                if self.verbose:
                    print(f"[vlm] request failed: {e}")
                return None
        if self.verbose:
            print(f"[vlm] {time.perf_counter() - t:.1f}s -> {text!r}")
        return text

    def describe(self, jpeg_bytes):
        return self.ask(jpeg_bytes, "Describe this image in one short sentence.")

    def verify(self, jpeg_bytes, label):
        """Check a detector hit. Returns (verdict, text); verdict is yes/no/unsure/error."""
        text = self.ask(
            jpeg_bytes,
            f"An object detector flagged a {label}. Is there a {label} in this image? "
            "Answer yes, no, or unsure, then one short sentence.",
        )
        if text is None:
            return "error", ""
        words = text.lower().split()
        first = words[0].strip(".,:;!") if words else ""
        return (first if first in ("yes", "no", "unsure") else "unsure"), text


    def observe(self, jpeg_bytes, prompt=None, dedupe=0.85):
        t = time.monotonic()
        text = self.ask(jpeg_bytes, prompt) if prompt else self.describe(jpeg_bytes)
        if text:
            with self._cap_lock:
                last = self.captions[-1][1] if self.captions else None
                if last is None or SequenceMatcher(None, last, text).ratio() < dedupe:
                    self.captions.append((t, text))
                    self.n_added += 1
        return text

    def summarize(self, last_k=5, max_tokens=60):
        """Summarize the last_k stored captions (text only, so much faster than describe)."""
        with self._cap_lock:
            recent = list(self.captions)[-last_k:]
        if not recent:
            return None
        if len(recent) == 1:
            return recent[0][1]                          # nothing to summarize
        now = time.monotonic()
        lines = "\n".join(f"{i}. ({now - t:.0f}s ago) {c}" for i, (t, c) in enumerate(recent, 1))
        prompt = ("Below are descriptions of consecutive camera frames, oldest first. "
                  "Summarize what happened in one or two short sentences. "
                  "Use only what the descriptions say.\n" + lines)
        return self.ask(None, prompt, max_tokens=max_tokens)