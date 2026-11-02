import math
import time
import zmq
import rclpy
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CompressedImage
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult

CMD_PORT = 5555
IMG_PORT = 5556
IMAGE_TOPIC = '/camera/left_ir/image_raw/compressed'
ODOM_TOPIC = '/visual_slam/tracking/odometry'
IMG_MIN_PERIOD = 0.2   # s -> at most 5 fps out
EXPLORE_STEP = 1.0     # m per exploration goal
EXPLORE_OFFSETS = [0.0, 0.5, -0.5, 1.0, -1.0]  # sideways alternatives (m)
BOUND = 9.0            # m, stay inside the +/-10 m global costmap
MAX_FAILS = 3
DIRS = {'north': (1.0, 0.0), 'west': (0.0, 1.0),
        'south': (-1.0, 0.0), 'east': (0.0, -1.0)}

HELP = ('commands: go x y; x y; ... | add x y | explore north|south|east|west | '
        'stop | status | images on|off | help')


def make_pose(nav, x, y, yaw=0.0):
    p = PoseStamped()
    p.header.frame_id = 'map'
    p.header.stamp = nav.get_clock().now().to_msg()
    p.pose.position.x = float(x)
    p.pose.position.y = float(y)
    p.pose.orientation.z = math.sin(yaw / 2.0)
    p.pose.orientation.w = math.cos(yaw / 2.0)
    return p


def parse_points(text):
    pts = []
    for chunk in text.split(';'):
        if not chunk.strip():
            continue
        vals = chunk.split()
        if len(vals) != 2:
            raise ValueError(f'bad point {chunk.strip()!r}, want "x y"')
        pts.append((float(vals[0]), float(vals[1])))
    return pts


class Commander:
    def __init__(self):
        rclpy.init()
        self.nav = BasicNavigator()
        self.state = 'idle'          # idle | waypoints | exploring
        self.waypoints = []
        self.wp_idx = 0
        self.pose = None
        self.explore_dir = None
        self.fails = 0
        self.last_result = ''
        self.img_sub = None
        self.last_img = 0.0

        ctx = zmq.Context()
        self.rep = ctx.socket(zmq.REP)
        self.rep.bind(f'tcp://*:{CMD_PORT}')
        self.pub = ctx.socket(zmq.PUB)
        self.pub.setsockopt(zmq.SNDHWM, 2)
        self.pub.bind(f'tcp://*:{IMG_PORT}')
        self.poller = zmq.Poller()
        self.poller.register(self.rep, zmq.POLLIN)

        self.nav.create_subscription(Odometry, ODOM_TOPIC, self.on_odom, 10)
        try:
            self.nav.waitUntilNav2Active(localizer='bt_navigator')
        except Exception as e:
            self.nav.get_logger().warn(f'continuing without Nav2 wait: {e}')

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
        try:
            self.pub.send_multipart(
                [b'left_ir', msg.format.encode(), bytes(msg.data)], flags=zmq.NOBLOCK)
        except zmq.Again:
            pass

    def set_images(self, on):
        if on and self.img_sub is None:
            self.img_sub = self.nav.create_subscription(
                CompressedImage, IMAGE_TOPIC, self.on_image, qos_profile_sensor_data)
        elif not on and self.img_sub is not None:
            self.nav.destroy_subscription(self.img_sub)
            self.img_sub = None

    # ---- motion ----
    def cancel(self):
        if self.state != 'idle':
            self.nav.cancelTask()
            t0 = time.time()
            while not self.nav.isTaskComplete() and time.time() - t0 < 3.0:
                pass
        self.state = 'idle'

    def start_waypoints(self, pts):
        self.cancel()
        if not pts:
            return 'error: no waypoints'
        self.waypoints = pts
        self.wp_idx = 0
        prev = self.pose[:2] if self.pose else (0.0, 0.0)
        poses = []
        for x, y in pts:
            yaw = math.atan2(y - prev[1], x - prev[0])
            poses.append(make_pose(self.nav, x, y, yaw))
            prev = (x, y)
        self.nav.followWaypoints(poses)
        self.state = 'waypoints'
        return f'ok: following {len(pts)} waypoints'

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
            if path is not None and len(path.poses) > 0:
                self.nav.goToPose(goal)
                return
        self.state = 'idle'
        self.last_result = f'explore {self.explore_dir}: boundary or blocked'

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
            self.last_result = f'waypoints: {res.name}'
            self.state = 'idle'
        elif self.state == 'exploring':
            self.fails = 0 if res == TaskResult.SUCCEEDED else self.fails + 1
            if self.fails >= MAX_FAILS:
                self.state = 'idle'
                self.last_result = f'explore {self.explore_dir}: stopped after {MAX_FAILS} failures'
            else:
                self.explore_step()

    # ---- text interface ----
    def status(self):
        pose = 'unknown'
        if self.pose:
            x, y, yaw = self.pose
            pose = f'({x:.2f}, {y:.2f}, {math.degrees(yaw):.0f}deg)'
        remaining = self.waypoints[self.wp_idx:] if self.state == 'waypoints' else []
        return (f'state={self.state} pose={pose} remaining={remaining} '
                f'explore={self.explore_dir if self.state == "exploring" else None} '
                f'last={self.last_result!r}')

    def handle(self, line):
        parts = line.strip().split(None, 1)
        if not parts:
            return 'error: empty command'
        verb = parts[0].lower()
        rest = parts[1] if len(parts) > 1 else ''
        try:
            if verb == 'go':
                return self.start_waypoints(parse_points(rest))
            if verb == 'add':
                pts = parse_points(rest)
                if len(pts) != 1:
                    return 'error: add takes one point, "add x y"'
                return self.add_waypoint(pts[0])
            if verb == 'explore':
                d = rest.strip().lower()
                if d not in DIRS:
                    return 'error: direction must be north, south, east or west'
                self.cancel()
                self.explore_dir = d
                self.fails = 0
                self.state = 'exploring'
                self.explore_step()
                return f'ok: exploring {d}' if self.state == 'exploring' else self.last_result
            if verb == 'stop':
                self.cancel()
                return 'ok: stopped'
            if verb == 'status':
                return self.status()
            if verb == 'images':
                arg = rest.strip().lower()
                if arg not in ('on', 'off'):
                    return 'error: images on|off'
                self.set_images(arg == 'on')
                return f'ok: images {arg}'
            if verb == 'help':
                return HELP
        except Exception as e:
            return f'error: {e}'
        return f'error: unknown command {verb!r}. {HELP}'

    def run(self):
        try:
            while rclpy.ok():
                if self.poller.poll(0):
                    self.rep.send_string(self.handle(self.rep.recv_string()))
                rclpy.spin_once(self.nav, timeout_sec=0.05)
                self.tick()
        except KeyboardInterrupt:
            pass
        finally:
            self.cancel()
            self.nav.destroy_node()
            rclpy.try_shutdown()


if __name__ == '__main__':
    Commander().run()
