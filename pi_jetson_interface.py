import struct
import time

import zmq


class JetsonLink:
    """Client for the Jetson commander.

    Frames:   Jetson PUB on frame_port, single-part messages: 8-byte '<d' capture time + JPEG bytes.
    Commands: Jetson PULL on cmd_port, JSON dicts, no replies (results appear in the Jetson's log).
    """

    def __init__(self, ip, frame_port=5555, cmd_port=5556):
        # ip is just the address, e.g. "192.168.1.18" (not "tcp://...").
        # If the commander was started with --ip, this must be that exact address.
        ctx = zmq.Context.instance()

        # frames in: keep only the newest (CONFLATE is fine because frames are single-part)
        self._frames = ctx.socket(zmq.SUB)
        self._frames.setsockopt(zmq.CONFLATE, 1)
        self._frames.setsockopt(zmq.SUBSCRIBE, b"")      # no topic prefix on this stream
        self._frames.connect(f"tcp://{ip}:{frame_port}")

        # commands out
        self._cmds = ctx.socket(zmq.PUSH)
        self._cmds.setsockopt(zmq.IMMEDIATE, 1)    # queue only on a live connection, so no stale commands replay on reconnect
        self._cmds.setsockopt(zmq.SNDTIMEO, 200)   # ms: never stall the main loop
        self._cmds.setsockopt(zmq.LINGER, 0)
        self._cmds.connect(f"tcp://{ip}:{cmd_port}")

        self.last_stamp = None                     # Jetson's capture time of the newest frame
        self._last_rx = None                       # when we last received a frame

    def get(self):
        """Newest unseen JPEG as bytes, or None if there isn't a new one."""
        try:
            msg = self._frames.recv(zmq.NOBLOCK)
        except zmq.Again:
            return None
        if len(msg) <= 8:
            return None
        self.last_stamp = struct.unpack("<d", msg[:8])[0]
        self._last_rx = time.monotonic()
        return msg[8:]

    def connected(self, timeout=3.0):
        """True if a frame has arrived within the last `timeout` seconds."""
        return self._last_rx is not None and time.monotonic() - self._last_rx < timeout

    def send(self, cmd, params=None):
        """Send a command, e.g. send('go', {'waypoints': [[1, 2], [3, 4]]}).
        Returns False if it couldn't be delivered."""
        try:
            self._cmds.send_json({"cmd": cmd, "params": params or {}, "t": time.time()})
            return True
        except zmq.Again:
            print("[jetson] command not sent (no connection)")
            return False

    def close(self):
        self._frames.close()
        self._cmds.close()