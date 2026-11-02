import time
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TwistStamped

TRACK_WIDTH = 0.20  # m between wheels (placeholder)
MAX_WHEEL = 0.50    # m/s clamp per wheel (placeholder)
TIMEOUT = 0.4       # s without /cmd_vel -> stop


class DummyTransport:
    """Swap this class for real hardware. send() takes wheel speeds in m/s."""

    def __init__(self):
        self.last = None
        self.last_print = 0.0

    def send(self, left, right):
        now = time.monotonic()
        stopping = left == 0.0 and right == 0.0
        changed = (self.last is None or abs(left - self.last[0]) > 0.01
                   or abs(right - self.last[1]) > 0.01)
        if changed and (stopping or now - self.last_print > 0.2):
            print(f'wheels left={left:+.3f} right={right:+.3f} m/s', flush=True)
            self.last = (left, right)
            self.last_print = now

    def stop(self):
        self.send(0.0, 0.0)


# Untested sketch of a serial version:
# class SerialTransport:
#     def __init__(self, port='/dev/ttyACM0', baud=115200):
#         import serial
#         self.s = serial.Serial(port, baud, timeout=0.1)
#     def send(self, left, right):
#         self.s.write(f'{left:.3f},{right:.3f}\n'.encode())
#     def stop(self):
#         self.send(0.0, 0.0)


class Driver(Node):
    def __init__(self, transport):
        super().__init__('chassis_driver')
        self.t = transport
        self.last_cmd = None
        self.moving = False
        self.create_subscription(TwistStamped, '/cmd_vel', self.on_cmd, 10)
        self.create_timer(0.05, self.watchdog)

    def on_cmd(self, msg):
        v = msg.twist.linear.x
        w = msg.twist.angular.z
        left = v - w * TRACK_WIDTH / 2.0
        right = v + w * TRACK_WIDTH / 2.0
        left = max(-MAX_WHEEL, min(MAX_WHEEL, left))
        right = max(-MAX_WHEEL, min(MAX_WHEEL, right))
        self.t.send(left, right)
        self.last_cmd = time.monotonic()
        self.moving = left != 0.0 or right != 0.0

    def watchdog(self):
        if self.last_cmd is None or not self.moving:
            return
        if time.monotonic() - self.last_cmd > TIMEOUT:
            self.t.stop()
            self.moving = False
            self.get_logger().warn(f'no /cmd_vel for {TIMEOUT}s, motors stopped')


def main():
    rclpy.init()
    transport = DummyTransport()
    node = Driver(transport)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        transport.stop()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
