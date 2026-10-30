import os
import queue
import threading
import time
from datetime import datetime

from pubsub import pub

MAX_BYTES = 200


class Mesh:
    def __init__(self, dev_path=None, allowed=None, min_interval=3.0, mock=False):
        self.mock = mock or os.environ.get("MESH_MOCK") == "1"
        self.dev_path = dev_path
        self.allowed = set(allowed or [])
        self.min_interval = min_interval
        self.inbox = queue.Queue()
        self.sent = []                      # mock mode: everything "transmitted", for assertions
        self._iface = None
        self._last_send = 0.0
        self._send_lock = threading.Lock()
        self._reconnecting = False

        if self.mock:
            print("[mesh] MOCK mode: no radio, sends print to the console")
        else:
            pub.subscribe(self._on_text, "meshtastic.receive.text")
            pub.subscribe(self._on_lost, "meshtastic.connection.lost")
            self._connect()

    def _connect(self):
        import meshtastic.serial_interface      # imported here so mock mode needs no radio setup
        self._iface = meshtastic.serial_interface.SerialInterface(devPath=self.dev_path)

    # --- receiving ---
    def _on_text(self, packet, interface):
        try:
            text = packet["decoded"]["text"]
        except KeyError:
            return
        sender = packet.get("fromId")
        if self.allowed and sender not in self.allowed:
            print(f"[mesh] ignored message from {sender}")
            return
        self.inbox.put((sender, text))

    def recv(self, timeout=None):
        try:
            return self.inbox.get(timeout=timeout)
        except queue.Empty:
            return None

    # --- mocking ---
    def inject(self, text, sender="!mock0000"):
        """Fake an incoming message. It goes through the same allowlist as a real one,
        so pass a sender that's in `allowed` (or leave allowed empty)."""
        self._on_text({"decoded": {"text": text}, "fromId": sender}, None)

    def start_console(self, sender="!mock0000"):
        """Mock mode: type lines into the terminal and they arrive as incoming messages."""
        def loop():
            while True:
                try:
                    line = input()
                except EOFError:
                    return
                if line.strip():
                    self.inject(line.strip(), sender)
        threading.Thread(target=loop, daemon=True).start()

    # --- sending ---
    def send(self, text, dest=None):
        data = text.encode()[:MAX_BYTES].decode(errors="ignore")
        if self.mock:
            self.sent.append((dest, data))
            print(f"[mesh:mock] -> {dest or 'broadcast'}: {data}")
            return True
        with self._send_lock:
            wait = self.min_interval - (time.monotonic() - self._last_send)
            if wait > 0:
                time.sleep(wait)
            try:
                if dest:
                    self._iface.sendText(data, destinationId=dest, wantAck=True)
                else:
                    self._iface.sendText(data)
                self._last_send = time.monotonic()
                return True
            except Exception as e:
                print(f"[mesh] send failed: {e}")
                return False

    # --- recovery ---
    def _on_lost(self, interface):
        if self._reconnecting:
            return
        self._reconnecting = True
        threading.Thread(target=self._reconnect, daemon=True).start()

    def _reconnect(self):
        print("[mesh] link to radio lost, retrying")
        while True:
            try:
                try:
                    self._iface.close()
                except Exception:
                    pass
                time.sleep(5)
                self._connect()
                print("[mesh] reconnected")
                break
            except Exception as e:
                print(f"[mesh] reconnect failed: {e}")
        self._reconnecting = False

    def close(self):
        if self._iface:
            self._iface.close()