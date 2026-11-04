from cpp_vlm import VLM
from mesh import Mesh
from laya import Laya
from detector import YoloDetector
from pi_jetson_interface import JetsonLink

import onnxruntime as ort
import itertools, queue, threading, time, os
from datetime import datetime
import io
from PIL import Image

def jpeg_size(data):
    return Image.open(io.BytesIO(data)).size       # reads only the header

MOCK = True
JETSON_URL = "192.168.1.18"
REFRESH_HZ = 30
YOLO_CONF = 0.5
JOBS_CAP = 1
VERBOSE = False
AUTO_UPDATE = True
UPDATE_TIME = 45
SUMMARY_K = 5
DETECT = {"person", "cup", "wine glass"}
ALERT_PROMPT = "describe the object in the image and what is happening in its context"
ALERT_MAX_CHARS = 128
NOTIFY_COOLDOWN = 10
CAPTION_PERIOD = 10.0
ALERT_TTL = 5

LAYA = Laya() #for parsing text input commands over lora
SVLM = VLM(verbose=VERBOSE) #for describing images (maybe unnecessary)
MESH = Mesh(mock=MOCK) #for lora connectivity
YOLO = YoloDetector() #image detector on the pi hailo8 accelerator (mocked on cpu here)
# JLINK = JetsonLink(JETSON_URL)
from webcam import WebcamSource
JLINK = WebcamSource()

VLM_RUNNING = threading.Event()
JOBS = queue.Queue()
OUTBOX = queue.Queue()
ALARMS = queue.Queue()
SEQ = itertools.count()
STOP = threading.Event()
JETSON_OUT = queue.Queue(maxsize=100)
MESH.start_console()

def to_jetson(cmd, params):
    try:
        JETSON_OUT.put_nowait((cmd, params))
    except queue.Full:
        pass

def VLM_worker():
    while not STOP.is_set():
        try:
            kind, frame, prompt, dest, stamp = JOBS.get(timeout=0.5)
        except queue.Empty:
            continue
        VLM_RUNNING.set()
        try:
            if kind == "observe":
                text = SVLM.observe(frame, prompt)
                if text:
                    to_jetson("vlm", {"kind": "observe", "prompt": prompt, "text": text, "stamp": stamp})
            elif kind == "look":
                text = SVLM.observe(frame, prompt)
                OUTBOX.put((dest, f"SEE: {text}" if text else "SEE: vlm unavailable"))
                if text:
                    to_jetson("vlm", {"kind": "look", "from": str(dest), "text": text, "stamp": stamp})
            elif kind == "summary":
                text = SVLM.summarize(last_k=SUMMARY_K)
                if text:
                    OUTBOX.put((dest, f"SUM: {text}"))
                    to_jetson("vlm", {"kind": "summary", "from": str(dest) if dest else None, "text": text})
            elif kind == "alert":
                try:
                    text = SVLM.observe(frame, ALERT_PROMPT.format(label=prompt))
                except Exception:
                    text = None
                text = text.strip()[:ALERT_MAX_CHARS] if text else None
                ALARMS.put((dest, f"ALARM {prompt}: {text}" if text else f"ALARM: {prompt}"))
                if text:
                    to_jetson("vlm", {"kind": "alert", "prompt": prompt, "text": text, "stamp": stamp})
            else:
                print(f"[worker] unknown job kind {kind!r}")
        except Exception as e:
            print(f"[worker] job failed: {e}")
        finally:
            VLM_RUNNING.clear()

def sender():
    while not STOP.is_set():
        try:
            dest, text = ALARMS.get_nowait()
        except queue.Empty:
            try:
                dest, text = OUTBOX.get(timeout=0.1)
            except queue.Empty:
                continue
        MESH.send(text, dest)

def vlm_idle():
    return JOBS.empty() and not VLM_RUNNING.is_set()

def drop_queued_observe():
    """An alarm fired: discard captions that haven't started. Everything else is returned
    so it can be put back behind the alert."""
    keep = []
    while True:
        try:
            job = JOBS.get_nowait()
        except queue.Empty:
            return keep
        if job[0] != "observe":
            keep.append(job)

def main():
    last_trigger, last_beat = {}, 0.0
    pending = {}
    last_caption = float("-inf")
    last_update, last_n = time.monotonic(), 0
    last_frame = None
    while not STOP.is_set():
        # print(f"[jobs] waiting={JOBS.qsize()} outbox={OUTBOX.qsize()}")
        t0 = time.monotonic()

        # AUTO SUMMARY
        summary_due = AUTO_UPDATE and t0 - last_update > UPDATE_TIME
        if summary_due and SVLM.n_added == last_n:         # nothing new since the last one
            last_update, summary_due = t0, False           # check again after another UPDATE_TIME
        if summary_due and vlm_idle():
            JOBS.put(("summary", None, None, None, None))
            last_update, last_n = t0, SVLM.n_added
            summary_due = False

        #YOLO
        frame = JLINK.get()
        new = []                                   # DETECT classes that just appeared in this frame
        if frame is not None:
            last_frame, last_stamp = frame, JLINK.last_stamp
            labels, items = [], []
            for d in YOLO.detect(frame):
                label = d["cls"]
                if d["conf"] > YOLO_CONF:
                    if label in DETECT and t0 - last_trigger.get(label, float("-inf")) > NOTIFY_COOLDOWN:
                        new.append(label)
                    last_trigger[label] = t0
                    labels.append(label)
                    items.append({"label": label, "conf": round(float(d["conf"]), 3),
                                  "box": [round(float(a), 4) for a in d["box"]]})
            if new:                                # alarm: clear waiting captions, alert goes first
                keep = drop_queued_observe()
                JOBS.put(("alert", bytes(frame), ", ".join(new), None, last_stamp))
                last_caption = t0                  # the alert already describes this frame, so don't caption again straight away
                for job in keep:
                    JOBS.put(job)                  # queued look/summary jobs go after it
            if items:
                JLINK.send("detections", {"stamp": last_stamp, "items": items})

        # caption for the latest frame, at most once per CAPTION_PERIOD, unless an alarm just fired or a summary is due
        if (frame is not None and not new and not summary_due and vlm_idle()
                and t0 - last_caption >= CAPTION_PERIOD):
            JOBS.put(("observe", frame, " ".join(labels), None, last_stamp))
            last_caption = t0



        while (msg := MESH.recv(timeout=0)):
            sender_id, text = msg
            cmd, params = LAYA.decode(text)

            if cmd is None:
                OUTBOX.put((sender_id, f"unclear ({params['reason']})"))
            elif cmd == "status":
                OUTBOX.put((sender_id, "OK, running"))
            elif cmd == "describe":
                if frame is not None:
                    JOBS.put(("look", last_frame, "Describe this image in one short sentence.", sender_id, last_stamp))
                else:
                    OUTBOX.put((sender_id, "no camera frame yet"))
            else:                                    # halt, resume, return to base, deviate, update
                OUTBOX.put((sender_id, f"OK: {cmd} {params or ''}".strip()))
                JLINK.send(cmd, params)

        for _ in range(5):                     # a few per loop, since each send can block briefly
            try:
                cmd_, params_ = JETSON_OUT.get_nowait()
            except queue.Empty:
                break
            JLINK.send(cmd_, params_)

        #MESH HEARTBEAT
        if t0 - last_beat > 45:
            OUTBOX.put((None, "<OK>"))
            last_beat = t0

        time.sleep(max(0.0, (REFRESH_HZ // 100) - (time.monotonic() - t0)))

if __name__ == "__main__":
    print("[main] pid", os.getpid(), "threads:", [t.name for t in threading.enumerate()])
    for fn in (VLM_worker, sender):
        threading.Thread(target=fn, daemon=True).start()
    try:
        main()
    except KeyboardInterrupt:
        pass
    finally:
        STOP.set()
        MESH.close()