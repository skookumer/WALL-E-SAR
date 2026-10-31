from cpp_vlm import VLM
from mesh import Mesh
from laya import Laya
from detector import YoloDetector

import onnxruntime as ort
import itertools, queue, threading, time, os
from datetime import datetime

MOCK = True
JETSON_URL = "tcp://192.168.1.50:5555"
REFRESH_HZ = 30
YOLO_CONF = 0.5
JOBS_CAP = 1
VERBOSE = False
AUTO_UPDATE = True
UPDATE_TIME = 45
SUMMARY_K = 5

LAYA = Laya() #for parsing text input commands over lora
SVLM = VLM(verbose=VERBOSE) #for describing images (maybe unnecessary)
MESH = Mesh(mock=MOCK) #for lora connectivity
YOLO = YoloDetector() #image detector on the pi hailo8 accelerator (mocked on cpu here)

if MOCK:
    from webcam import WebcamSource
    IMG_SOURCE = WebcamSource()
else:
    from pi_jetson_interface import JetsonLink
    IMG_SOURCE = JetsonLink(JETSON_URL)

VLM_BUSY = threading.Lock()
JOBS = queue.Queue()
OUTBOX = queue.Queue()
SEQ = itertools.count()
STOP = threading.Event()
MESH.start_console()

def VLM_worker():
    while not STOP.is_set():
        try:
            kind, frame, prompt, dest = JOBS.get(timeout=0.5)
        except queue.Empty:
            continue
        try:
            if kind == "observe":                    # automatic: store the caption, send nothing
                SVLM.observe(frame, prompt)
            elif kind == "look":                     # operator asked: answer them directly
                text = SVLM.observe(frame, prompt)
                OUTBOX.put((dest, f"SEE: {text}" if text else "SEE: vlm unavailable"))
            elif kind == "summary":                  # scheduled (dest=None, broadcast) or requested
                text = SVLM.summarize(last_k=SUMMARY_K)
                if text:
                    OUTBOX.put((dest, f"SUM: {text}"))
        except Exception as e:
            print(f"[worker] job failed: {e}")
        finally:
            VLM_BUSY.release()

def sender():
    while not STOP.is_set():
        try:
            dest, text = OUTBOX.get(timeout=0.5)
        except queue.Empty:
            continue
        MESH.send(text, dest) 

def main():
    last_trigger, last_beat = {}, 0.0
    last_update, last_n = time.monotonic(), 0
    last_frame = None
    while not STOP.is_set():
        # print(f"[jobs] waiting={JOBS.qsize()} outbox={OUTBOX.qsize()}")
        t0 = time.monotonic()

        # AUTO SUMMARY
        summary_due = AUTO_UPDATE and t0 - last_update > UPDATE_TIME
        if summary_due and SVLM.n_added == last_n:         # nothing new since the last one
            last_update, summary_due = t0, False           # check again after another UPDATE_TIME
        if summary_due and VLM_BUSY.acquire(blocking=False):
            JOBS.put(("summary", None, None, None))
            last_update, last_n = t0, SVLM.n_added
            summary_due = False

        #YOLO
        frame = IMG_SOURCE.get()
        if frame is not None:
            labels = []
            for d in YOLO.detect(frame):
                label = d["cls"]
                if d["conf"] > YOLO_CONF:
                    last_trigger[label] = t0
                    labels.append(label)
            if not summary_due and VLM_BUSY.acquire(blocking=False):
                prompt = f'{" ".join(labels)}'
                JOBS.put(("observe", frame, prompt, None))

        while (msg := MESH.recv(timeout=0)):
            sender_id, text = msg
            cmd, params = LAYA.decode(text)

            if cmd is None:
                OUTBOX.put((sender_id, f"unclear ({params['reason']})"))
            elif cmd == "status":
                OUTBOX.put((sender_id, "OK, running"))
            elif cmd == "describe":
                if frame is not None:
                    JOBS.put(("look", frame, "Describe this image in one short sentence.", sender_id))
                else:
                    OUTBOX.put((sender_id, "no camera frame yet"))
            else:                                    # halt, resume, return to base, deviate, update
                OUTBOX.put((sender_id, f"OK: {cmd} {params or ''}".strip()))
                send_to_jetson(cmd, params)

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