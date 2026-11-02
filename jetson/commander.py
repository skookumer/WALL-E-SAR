import argparse
import json
import math
import re
import struct
import time

import rclpy
import zmq
from geometry_msgs.msg import PoseStamped
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage

FRAME_PORT = 5555          # PUB: frames out (the Pi's SUB connects here)
CMD_PORT = 5556            # PULL: commands in (the Pi's PUSH connects here)
IMAGE_TOPIC = '/camera/left_ir/image_raw/compressed'
ODOM_TOPIC = '/visual_slam/tracking/odometry'
IMG_MIN_PERIOD = 0.1       # s between forwarded frames (10 fps max)
HEARTBEAT_TIMEOUT = None   # s of silence before halting; None = off
BOUND = 9.0                # m, stay inside the +/-10 m global costmap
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
    """Two kinds of motion:

    mission  the original path. Only 'go' and 'add' change it, and it remembers how far
             the robot got (mission_idx), so 'resume' can carry on from there.
    detour   a temporary run ('explore', 'return to base'). It never changes the mission
             itself. A return trip does move mission_idx backwards as it retraces
             waypoints, so 'resume' after a halt walks the path forward again in order.
    """

    def __init__(self, ip='*', images=True):
        rclpy.init()
        self.nav = BasicNavigator()
        self.log = self.nav.get_logger()

        self.state = 'idle'        # idle | mission | detour (what Nav2 is doing right now)
        self.run_offset = 0        # mission index of the current mission run's first waypoint
        self.back_from = None      # return trip only: mission_idx when the trip started
        self.mission = []          # [(x, y), ...]
        self.mission_idx = 0       # next mission waypoint not yet reached

        self.pose = None           # (x, y, yaw) from odometry
        self.base = None           # first pose seen = home
        self.nav2_ready = False
        self.last_result = ''
        self.last_rx = time.monotonic()
        self.last_img = 0.0
        self.warned_format = False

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
        if self.base is None:
            self.base = self.pose
            self.log.info(f'base set to ({p.position.x:.2f}, {p.position.y:.2f})')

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
        """Stop whatever Nav2 is doing. The mission and its progress are kept."""
        if self.state != 'idle':
            self.nav.cancelTask()
            t0 = time.time()
            while not self.nav.isTaskComplete() and time.time() - t0 < 3.0:
                time.sleep(0.02)
        self.state = 'idle'

    def follow(self, pts, kind, offset=0, back_from=None):
        """Cancel the current run and drive through pts. Returns an error string, or None."""
        if not self.check_nav2():
            return 'error: Nav2 not ready'
        if not pts:
            return 'error: no waypoints'
        self.cancel()
        prev = self.pose[:2] if self.pose else (0.0, 0.0)
        poses = []
        for x, y in pts:
            poses.append(make_pose(self.nav, x, y, math.atan2(y - prev[1], x - prev[0])))
            prev = (x, y)
        if not self.nav.followWaypoints(poses):
            return 'error: Nav2 rejected the waypoints (is it active?)'
        self.state = kind
        self.run_offset = offset
        self.back_from = back_from
        return None

    def run_mission(self, idx):
        err = self.follow(self.mission[idx:], 'mission', offset=idx)
        return err or f'following mission, {len(self.mission) - idx} waypoints left'

    def path_home(self):
        """Mission waypoints already reached, newest first, then the base."""
        back = list(reversed(self.mission[:self.mission_idx]))
        back.append(self.base[:2])
        return back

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

    def tick(self):
        if self.state == 'idle':
            return
        returning = self.state == 'detour' and self.back_from is not None
        if not self.nav.isTaskComplete():
            fb = self.nav.getFeedback()
            if fb is not None:
                if self.state == 'mission':
                    self.mission_idx = self.run_offset + fb.current_waypoint
                elif returning:
                    # heading for mission[back_from - 1 - j], so the next one going forward is back_from - j
                    self.mission_idx = max(0, self.back_from - fb.current_waypoint)
            return
        res = self.nav.getResult()
        if res == TaskResult.SUCCEEDED:
            if self.state == 'mission':
                self.mission_idx = len(self.mission)
            elif returning:
                self.mission_idx = 0
        self.last_result = f'{self.state}: {getattr(res, "name", res)}'
        self.state = 'idle'
        self.log.info(self.last_result)

    # ---- commands ----
    def status(self):
        pose = 'unknown'
        if self.pose:
            x, y, yaw = self.pose
            pose = f'({x:.2f}, {y:.2f}, {math.degrees(yaw):.0f}deg)'
        return (f'state={self.state} nav2={"up" if self.check_nav2() else "not ready"} '
                f'pose={pose} mission_left={self.mission[self.mission_idx:]} '
                f'last={self.last_result!r}')

    def handle_message(self, msg):
        cmd = str(msg.get('cmd', '')).lower()
        params = msg.get('params') or {}
        try:
            if cmd == 'go':                      # new mission, replaces the old one
                pts = [(float(p[0]), float(p[1])) for p in params['waypoints']]
                err = self.follow(pts, 'mission')
                if err:
                    return err
                self.mission, self.mission_idx = pts, 0
                return f'following {len(pts)} waypoints'
            if cmd == 'add':                     # extend the mission
                self.mission.append((float(params['x']), float(params['y'])))
                if self.state == 'mission':
                    return self.run_mission(self.mission_idx)
                return f'added; {len(self.mission) - self.mission_idx} mission waypoints left'
            if cmd == 'explore':                 # temporary boundary goal, mission untouched
                if self.pose is None:
                    return 'error: no pose yet'
                goal = self.boundary_goal(params.get('direction', params.get('dir')))
                return self.follow([goal], 'detour') or f'exploring toward {goal}'
            if cmd == 'return to base':          # retrace reached waypoints, then base
                if self.base is None:
                    return 'error: no base pose yet'
                path = self.path_home()
                return (self.follow(path, 'detour', back_from=self.mission_idx)
                        or f'returning to base via {len(path) - 1} waypoints')
            if cmd in ('halt', 'stop'):          # stop in place, mission progress is kept
                self.cancel()
                return f'halted, {len(self.mission) - self.mission_idx} mission waypoints left'
            if cmd == 'resume':                  # back to the original mission
                if self.mission_idx >= len(self.mission):
                    return 'error: no mission to resume'
                return self.run_mission(self.mission_idx)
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
                    self.log.warn('link silent, halting')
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