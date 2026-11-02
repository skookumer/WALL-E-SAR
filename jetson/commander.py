import argparse
import json
import math
import struct
import time
import zmq
import rclpy
import re
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CompressedImage
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult

FRAME_PORT = 5555          # PUB: frames out (the Pi's SUB connects here)
CMD_PORT = 5556            # PULL: commands in (the Pi's PUSH connects here)
IMAGE_TOPIC = '/camera/left_ir/image_raw/compressed'
ODOM_TOPIC = '/visual_slam/tracking/odometry'
IMG_MIN_PERIOD = 0.1       # s between forwarded frames (10 fps max)
HEARTBEAT_TIMEOUT = None   # s of silence before stopping; None = off
EXPLORE_STEP = 1.0         # m per exploration goal
EXPLORE_OFFSETS = [0.0, 0.5, -0.5, 1.0, -1.0]   # sideways alternatives (m)
BOUND = 9.0                # m, stay inside the +/-10 m global costmap
MAX_FAILS = 3
# map frame: +x north, +y west
DIRS = {'north': (1.0, 0.0), 'west': (0.0, 1.0),
        'south': (-1.0, 0.0), 'east': (0.0, -1.0)}


def make_pose(nav, x, y, yaw=0.0):
    p = PoseStamped()
    p.header.frame_id = 'map'
    p.header.stamp = nav.get_clock().now().to_msg()
    p.pose.position.x = float(x)
    p.pose.position.y = float(y)
    p.pose.orientation.z = math.sin(yaw / 2.0)
    p.pose.orientation.w = math.cos(yaw / 2.0)
    return p


class Commander:
    def __init__(self, ip='*', images=True):
        rclpy.init()
        self.nav = BasicNavigator()
        self.log = self.nav.get_logger()
        self.state = 'idle'          # idle | waypoints | exploring
        self.waypoints = []
        self.wp_idx = 0
        self.pose = None
        self.explore_dir = None
        self.fails = 0
        self.last_result = ''
        self.last_img = 0.0
        self.warned_format = False
        self.last_rx = time.monotonic()
        self.nav2_ready = False

        ctx = zmq.Context.instance()
        self.pub = ctx.socket(zmq.PUB)
        self.pub.setsockopt(zmq.SNDHWM, 2)
        self.pub.setsockopt(zmq.LINGER, 0)
        self.pub.bind(f'tcp://{ip}:{FRAME_PORT}')
        self.pull = ctx.socket(zmq.PULL)
        self.pull.setsockopt(zmq.LINGER, 0)
        self.pull.bind(f'tcp://{ip}:{CMD_PORT}')

        self.nav.create_subscription(Odometry, ODOM_TOPIC, self.on_odom, 10)
        if images:
            self.nav.create_subscription(
                CompressedImage, IMAGE_TOPIC, self.on_image, qos_profile_sensor_data)
        self.log.info(f'commander ready on {ip}: frames {FRAME_PORT}, commands {CMD_PORT} '
                      '(not waiting for Nav2)')

    # ---- Nav2 readiness (non-blocking) ----
    def check_nav2(self):
        if self.nav2_ready:
            return True
        try:
            ok = (self.nav.nav_to_pose_client.server_is_ready()
                  and self.nav.follow_waypoints_client.server_is_ready())
        except Exception:
            ok = False
        if ok:
            self.nav2_ready = True
            self.log.info('Nav2 action servers are up')
        return ok

    # ---- inputs ----
    def on_odom(self, msg):
        p = msg.pose.pose
        q = p.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                         1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.pose = (p.position.x, p.position.y, yaw)

    def on_image(self, msg):
        now = time.monotonic()
        if now - self.last_img < IMG_MIN_PERIOD:
            return
        self.last_img = now
        if 'jpeg' not in msg.format.lower() and not self.warned_format:
            self.warned_format = True
            self.log.warn(f'image format is {msg.format!r}, the Pi expects JPEG')
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if abs(t - time.time()) > 3600.0:    # device clock, not wall time
            t = time.time()
        try:
            self.pub.send(struct.pack('<d', t) + bytes(msg.data), flags=zmq.NOBLOCK)
        except zmq.Again:
            pass

    # ---- motion ----
    def cancel(self):
        if self.state != 'idle':
            self.nav.cancelTask()
            t0 = time.time()
            while not self.nav.isTaskComplete() and time.time() - t0 < 3.0:
                time.sleep(0.02)
        self.state = 'idle'

    def start_waypoints(self, pts):
        if not self.check_nav2():
            return 'error: Nav2 not ready'
        self.cancel()
        if not pts:
            return 'error: no waypoints'
        prev = self.pose[:2] if self.pose else (0.0, 0.0)
        poses = []
        for x, y in pts:
            poses.append(make_pose(self.nav, x, y, math.atan2(y - prev[1], x - prev[0])))
            prev = (x, y)
        if not self.nav.followWaypoints(poses):
            return 'error: Nav2 rejected the waypoints (is it active?)'
        self.waypoints = pts
        self.wp_idx = 0
        self.state = 'waypoints'
        return f'following {len(pts)} waypoints'

    def add_waypoint(self, pt):
        remaining = self.waypoints[self.wp_idx:] if self.state == 'waypoints' else []
        return self.start_waypoints(remaining + [pt])

    def explore_step(self):
        if self.pose is None:
            self.state = 'idle'
            self.last_result = 'explore: no pose yet'
            return
        x, y, _ = self.pose
        dx, dy = DIRS[self.explore_dir]
        lx, ly = -dy, dx
        yaw = math.atan2(dy, dx)
        start = make_pose(self.nav, x, y, yaw)
        for off in EXPLORE_OFFSETS:
            gx = x + EXPLORE_STEP * dx + off * lx
            gy = y + EXPLORE_STEP * dy + off * ly
            if abs(gx) > BOUND or abs(gy) > BOUND:
                continue
            goal = make_pose(self.nav, gx, gy, yaw)
            path = self.nav.getPath(start, goal)
            if path is not None and len(path.poses) > 0 and self.nav.goToPose(goal):
                return
        self.state = 'idle'
        self.last_result = f'explore {self.explore_dir}: boundary or blocked'
        self.log.info(self.last_result)

    def tick(self):
        if self.state == 'idle':
            return
        if not self.nav.isTaskComplete():
            fb = self.nav.getFeedback()
            if self.state == 'waypoints' and fb is not None:
                self.wp_idx = fb.current_waypoint
            return
        res = self.nav.getResult()
        if self.state == 'waypoints':
            self.last_result = f'waypoints: {getattr(res, "name", res)}'
            self.state = 'idle'
            self.log.info(self.last_result)
        elif self.state == 'exploring':
            self.fails = 0 if res == TaskResult.SUCCEEDED else self.fails + 1
            if self.fails >= MAX_FAILS:
                self.state = 'idle'
                self.last_result = f'explore {self.explore_dir}: stopped after {MAX_FAILS} failures'
                self.log.info(self.last_result)
            else:
                self.explore_step()

    # ---- commands ----
    def status(self):
        pose = 'unknown'
        if self.pose:
            x, y, yaw = self.pose
            pose = f'({x:.2f}, {y:.2f}, {math.degrees(yaw):.0f}deg)'
        remaining = self.waypoints[self.wp_idx:] if self.state == 'waypoints' else []
        return (f'state={self.state} nav2={"up" if self.check_nav2() else "not ready"} '
                f'pose={pose} remaining={remaining} '
                f'explore={self.explore_dir if self.state == "exploring" else None} '
                f'last={self.last_result!r}')

    def boundary_goal(self, text):
        """Waypoint on the costmap boundary for e.g. 'north' or 'northeast'."""
        dirs = set(re.findall(r'north|south|east|west', str(text).lower()))
        if not dirs or {'north', 'south'} <= dirs or {'east', 'west'} <= dirs:
            raise ValueError(f'bad direction {text!r}')
        x, y, _ = self.pose
        for d in dirs:
            dx, dy = DIRS[d]
            if dx:
                x = BOUND * dx
            if dy:
                y = BOUND * dy
        return (x, y)

    def handle_message(self, msg):
        cmd = str(msg.get('cmd', '')).lower()
        params = msg.get('params') or {}
        try:
            if cmd == 'go':
                return self.start_waypoints(
                    [(float(p[0]), float(p[1])) for p in params['waypoints']])
            if cmd == 'explore':
                if self.pose is None:
                    return 'error: no pose yet'
                goal = self.boundary_goal(params.get('direction', params.get('dir')))
                return self.start_waypoints([goal])
            if cmd == 'stop':
                self.cancel()
                return 'stopped'
            if cmd == 'status':
                return self.status()
            if cmd == 'heartbeat':
                return ''
        except (KeyError, TypeError, ValueError, IndexError) as e:
            return f'error: bad params for {cmd!r}: {e!r}'
        return f'error: unknown cmd {cmd!r}'

    def poll_commands(self):
        while self.pull.poll(0):
            raw = self.pull.recv()
            try:
                msg = json.loads(raw)
                if not isinstance(msg, dict):
                    raise ValueError('not a JSON object')
            except ValueError as e:
                self.log.warn(f'bad command message: {e}')
                continue
            self.last_rx = time.monotonic()
            if msg.get('cmd') != 'heartbeat':      # skip heartbeats so they don't flood the log
                self.log.info(f'received: {msg.get("cmd")} {msg.get("params") or ""}')
            try:
                out = self.handle_message(msg)
            except Exception as e:
                out = f'error: {e!r}'
            if out:
                self.log.info(f'[{msg.get("cmd")}] {out}')

    def run(self):
        try:
            while rclpy.ok():
                self.poll_commands()
                rclpy.spin_once(self.nav, timeout_sec=0.05)
                self.tick()
                if (HEARTBEAT_TIMEOUT and self.state != 'idle'
                        and time.monotonic() - self.last_rx > HEARTBEAT_TIMEOUT):
                    self.log.warn('link silent, stopping')
                    self.cancel()
        except KeyboardInterrupt:
            pass
        except Exception:
            if rclpy.ok():          # a real error, not a shutdown race
                raise
        finally:
            try:
                self.cancel()
            except Exception:
                pass
            try:
                self.nav.destroy_node()
            except Exception:
                pass
            rclpy.try_shutdown()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--no-images', action='store_true')
    ap.add_argument('--ip', default='*')
    a = ap.parse_args()
    Commander(ip=a.ip, images=not a.no_images).run()