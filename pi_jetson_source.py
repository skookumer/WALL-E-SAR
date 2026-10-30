import struct
import zmq

class FrameSource:
    def __init__(self, url):
        self.sock = zmq.Context.instance().socket(zmq.SUB)
        self.sock.setsockopt(zmq.CONFLATE, 1)        # keep only the newest frame
        self.sock.setsockopt(zmq.SUBSCRIBE, b"")
        self.sock.connect(url)                       # reconnects automatically if the Jetson starts later
        self.last_stamp = None

    def get(self):
        """Newest unseen JPEG as bytes, or None if nothing new has arrived."""
        try:
            msg = self.sock.recv(zmq.NOBLOCK)
        except zmq.Again:
            return None
        self.last_stamp = struct.unpack("<d", msg[:8])[0]   # capture time on the Jetson
        return msg[8:]

    def close(self):
        self.sock.close()