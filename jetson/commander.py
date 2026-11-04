import argparse
import json
import math
import os
import re
import struct
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import rclpy
import zmq
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
try:
    from nvblox_msgs.srv import FilePath
except ImportError:
    FilePath = None

FRAME_PORT = 5555          # PUB: frames out (the Pi's SUB connects here)
CMD_PORT = 5556            # PULL: commands in (the Pi's PUSH connects here)
REPLY_PORT = 5557          # PUB: answers to the Pi's get_/update_ requests (the Pi's SUB connects here)
IMAGE_TOPIC = '/camera/left_ir/image_raw/compressed'
ODOM_TOPIC = '/visual_slam/tracking/odometry'
COV_TOPIC = '/visual_slam/tracking/vo_pose_covariance'   # preferred covariance source
IMG_MIN_PERIOD = 0.1       # s between forwarded frames (10 fps max)
HEARTBEAT_TIMEOUT = None   # s of silence before halting; None = off
BOUND = 9.0                # m, stay inside the +/-10 m global costmap
NVBLOX_NODE = '/nvblox_node'
MESH_DIR = Path(__file__).resolve().with_name('meshes')    # saved meshes go here
MESH_SAVE = {'save_ply': '.ply'}   # nvblox service -> file extension. Add 'save_map': '.nvblx' to keep the reloadable map too
MESH_TIMEOUT = 30.0        # s to wait for nvblox to answer a save request
AUTO_RETURN = True         # go back to the base when the last mission waypoint is reached
ARRIVE_TOL = 0.3           # m, a leading waypoint this close to the robot counts as already reached
MAP_LOG = Path(__file__).resolve().with_name('map_log.jsonl')   # one JSON object per line
GATE_CHI2_2D = 9.21        # 99% gate for a 2-D Gaussian (squared Mahalanobis distance)
DEPTH_TOPIC = '/camera/depth/image_raw'          # same topics nvblox uses
DEPTH_INFO_TOPIC = '/camera/depth/camera_info'
DEPTH_KEEP = 30            # recent depth frames kept for matching (~1 s)
SENT_KEEP = 200            # recent frames sent to the Pi that detections may refer to
POSE_KEEP = 100            # recent poses kept for matching
STAMP_TOL = 0.05           # s, largest stamp gap between an IR frame and its depth frame
POSE_TOL = 0.15            # s, same for the pose
CENTER_HALF = 3            # depth = median over a (2n+1)x(2n+1) pixel window at the box centre
LANDMARKS_FILE = Path(__file__).resolve().with_name('landmarks.json')
LANDMARK_SIGMA = 0.10      # m, default uncertainty of a landmark's mapped position
MATCH_RADIUS = 1.5         # m, match gate when there is no covariance to gate with
OBS_RANGE_FRAC = 0.03      # depth noise along the line of sight, as a fraction of range
OBS_LATERAL = 0.05         # m, sideways noise (box centre vs object centre, pixel error)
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


def parse_landmarks(items):
    """[{'id', 'label', 'x', 'y', 'sigma'?}, ...] -> internal landmark dicts. Raises on bad data."""
    out, seen = [], set()
    for l in items:
        lm = {'id': str(l['id']), 'label': str(l['label']).lower(),
              'xy': np.array([float(l['x']), float(l['y'])]),
              'sigma': float(l.get('sigma', LANDMARK_SIGMA))}
        if lm['id'] in seen:
            raise ValueError(f"duplicate id {lm['id']!r}")
        if not np.all(np.isfinite(lm['xy'])) or not math.isfinite(lm['sigma']) or lm['sigma'] < 0:
            raise ValueError(f"bad numbers in landmark {lm['id']!r}")
        seen.add(lm['id'])
        out.append(lm)
    return out


def nearest(buf, t, tol):
    """Value in buf (stamp -> value) whose stamp is closest to t, if within tol seconds."""
    if not buf:
        return None
    k = min(buf, key=lambda s: abs(s - t))
    return buf[k] if abs(k - t) <= tol else None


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
        self.run_skip = 0          # leading waypoints of the current run that were already reached
        self.mission = []          # [(x, y), ...]
        self.mission_idx = 0       # next mission waypoint not yet reached

        self.pose = None           # (x, y, yaw) from odometry
        self.base = None           # first pose seen = home
        self.cov = None            # latest covariance: {'t', 'src', 'mean', 'matrix'}
        self.depth = OrderedDict()      # header stamp -> (depth array, metres per unit)
        self.sent = OrderedDict()       # stamp sent to the Pi -> the frame's header stamp
        self.pose_hist = OrderedDict()  # header stamp -> (x, y, yaw)
        self.dinfo = None               # (fx, cx, width) of the depth camera
        self.warned_depth = False
        self.log_f = open(MAP_LOG, 'a', buffering=1)    # line-buffered map log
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
        self.reply_pub = ctx.socket(zmq.PUB)
        self.reply_pub.setsockopt(zmq.LINGER, 0)
        self.reply_pub.bind(f'tcp://{ip}:{REPLY_PORT}')

        self.nav.create_subscription(Odometry, ODOM_TOPIC, self.on_odom, 10)
        self.nav.create_subscription(
            PoseWithCovarianceStamped, COV_TOPIC, self.on_pose_cov, qos_profile_sensor_data)
        self.nav.create_subscription(Image, DEPTH_TOPIC, self.on_depth, qos_profile_sensor_data)
        self.nav.create_subscription(
            CameraInfo, DEPTH_INFO_TOPIC, self.on_depth_info, qos_profile_sensor_data)
        if images:
            self.nav.create_subscription(
                CompressedImage, IMAGE_TOPIC, self.on_image, qos_profile_sensor_data)
        self.log.info(f'commander ready on {ip}: frames {FRAME_PORT}, commands {CMD_PORT} '
                      '(not waiting for Nav2)')
        self.landmarks = []
        self.load_landmarks()
        self.mesh_pending = []     # save requests nvblox hasn't answered yet
        self.mesh_clients = {}
        if FilePath is not None:
            self.mesh_clients = {svc: self.nav.create_client(FilePath, f'{NVBLOX_NODE}/{svc}')
                                 for svc in MESH_SAVE}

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
        self.store_cov('odom', p, msg.pose.covariance)    # fallback source
        self.pose_hist[msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9] = self.pose
        while len(self.pose_hist) > POSE_KEEP:
            self.pose_hist.popitem(last=False)
        if self.base is None:
            self.base = self.pose
            self.log.info(f'base set to ({p.position.x:.2f}, {p.position.y:.2f})')

    def on_pose_cov(self, msg):
        self.store_cov('vo', msg.pose.pose, msg.pose.covariance)

    def store_cov(self, src, pose, cov):
        now = time.monotonic()
        # the dedicated topic wins while it is live; odometry only fills in when it isn't
        if src == 'odom' and self.cov and self.cov['src'] == 'vo' and now - self.cov['t'] < 1.0:
            return
        self.cov = {'t': now, 'src': src,
                    'mean': (pose.position.x, pose.position.y),
                    'matrix': np.array(cov, dtype=float).reshape(6, 6)}

    def get_covariance(self, max_age=1.0):
        """Latest position uncertainty, or None if there is none, it is older than
        max_age seconds, or it is all zero (zero means 'no information', not 'certain').

        Returns {'mean': (x, y), 'cov_xy': 2x2 array, 'var_yaw': float,
                 'std_xy': (sx, sy), 'age': s, 'source': 'vo' | 'odom'}."""
        c = self.cov
        if c is None:
            return None
        age = time.monotonic() - c['t']
        cov_xy = c['matrix'][:2, :2]
        if age > max_age or not cov_xy.any():
            return None
        return {'mean': c['mean'], 'cov_xy': cov_xy, 'var_yaw': float(c['matrix'][5, 5]),
                'std_xy': tuple(float(v) for v in np.sqrt(np.diag(cov_xy))),
                'age': age, 'source': c['src']}

    def infer(self, q, m_k, R_obs, cov, mu=None):
        """Bayesian update for a sighting that was matched to a landmark. Pure computation:
        nothing here changes the pose, the base, the mission or any transform.

        q      where the detection put the object in the map frame (x, y)
        m_k    where the landmark database says it is (x, y)
        R_obs  2x2 observation noise in the map frame (range, sideways, heading, landmark)
        cov    result of get_covariance()
        mu     robot position when the frame was taken; defaults to the latest pose mean"""
        if cov is None:
            return {'covariance': None}
        q, m_k = np.asarray(q, dtype=float), np.asarray(m_k, dtype=float)
        try:
            eps = 1e-9 * np.eye(2)
            mu = np.array(cov['mean'] if mu is None else mu, dtype=float)
            Sigma = cov['cov_xy'] + eps
            R = np.asarray(R_obs, dtype=float).reshape(2, 2) + eps
            S = Sigma + R                                  # spread of q if the landmark is really at m_k
            d = q - m_k                                    # innovation
            m2 = float(d @ np.linalg.solve(S, d))          # squared Mahalanobis distance
            loglik = -0.5 * (m2 + np.linalg.slogdet(2 * np.pi * S)[1])
            r_obs = mu + (m_k - q)                         # robot position implied by this sighting
            Sinv, Rinv = np.linalg.inv(Sigma), np.linalg.inv(R)
            post = np.linalg.inv(Sinv + Rinv)              # information-weighted fusion
            fused = post @ (Sinv @ mu + Rinv @ r_obs)
            return {'covariance': {'source': cov['source'], 'age': cov['age'],
                                   'mean': mu.tolist(), 'cov_xy': Sigma.tolist(),
                                   'var_yaw': cov['var_yaw']},
                    'innovation': d.tolist(), 'mahalanobis2': m2,
                    'log_likelihood': float(loglik), 'gated_out': m2 > GATE_CHI2_2D,
                    'fused_mean': fused.tolist(), 'fused_cov': post.tolist()}
        except np.linalg.LinAlgError:
            return {'error': 'singular covariance'}

    def log_observation(self, obj_id, q, m_k, R_obs, max_age=1.0):
        """Run infer() for a sighting and append it to the map log. Returns the record."""
        rec = {'t': time.time(), 'obj': obj_id, 'q': list(map(float, q)), 'm_k': list(map(float, m_k)),
               'state': self.state, 'mission_idx': self.mission_idx, 'applied': False}
        rec.update(self.infer(q, m_k, R_obs, self.get_covariance(max_age)))
        self.write_log(rec)
        return rec

    # ---- landmarks ----
    def load_landmarks(self):
        """landmarks.json: {"landmarks": [{"id": "cup_1", "label": "cup", "x": 4.1, "y": 2.0,
        "sigma": 0.1}, ...]}  (sigma optional)."""
        try:
            with open(LANDMARKS_FILE) as f:
                data = json.load(f)
            self.landmarks = parse_landmarks(data['landmarks'])
            self.log.info(f'loaded {len(self.landmarks)} landmarks from {LANDMARKS_FILE.name}')
        except FileNotFoundError:
            self.landmarks = []
            self.log.info(f'no {LANDMARKS_FILE.name}: landmark matching is off')
        except (KeyError, TypeError, ValueError) as e:
            self.landmarks = []
            self.log.warn(f'bad {LANDMARKS_FILE.name} ({e!r}): landmark matching is off')

    # ---- lists shared with the Pi (each returns the reply dict the Pi receives) ----
    def reply(self, msg):
        try:
            self.reply_pub.send_json(msg, flags=zmq.NOBLOCK)
        except zmq.Again:
            pass

    def landmark_dicts(self):
        return [{'id': l['id'], 'label': l['label'], 'x': float(l['xy'][0]),
                 'y': float(l['xy'][1]), 'sigma': l['sigma']} for l in self.landmarks]

    def save_landmarks(self):
        """Write the database back to landmarks.json so it survives a restart."""
        try:
            tmp = LANDMARKS_FILE.with_suffix('.json.tmp')
            tmp.write_text(json.dumps({'landmarks': self.landmark_dicts()}, indent=1))
            os.replace(tmp, LANDMARKS_FILE)
            return True
        except OSError as e:
            self.log.warn(f'could not save {LANDMARKS_FILE.name}: {e!r}')
            return False

    def get_coordinates(self, req=None):
        """The mission waypoints, and how far through them the robot is."""
        return {'req': req, 'kind': 'coordinates', 'ok': True,
                'waypoints': [list(p) for p in self.mission],
                'next_idx': self.mission_idx, 'state': self.state}

    def update_coordinates(self, coords, req=None):
        """Replace the mission waypoints. A mission that is running restarts from the first
        new waypoint; otherwise the list is only stored and 'resume' drives it."""
        out = {'req': req, 'kind': 'coordinates'}
        try:
            pts = [(float(p[0]), float(p[1])) for p in coords]
            if not all(math.isfinite(v) for p in pts for v in p):
                raise ValueError('non-finite value')
        except (TypeError, ValueError, IndexError) as e:
            return {**out, 'ok': False, 'error': f'bad coordinates: {e}'}
        if self.state == 'mission':
            if pts:
                err = self.follow(pts, 'mission')
                if err:
                    return {**out, 'ok': False, 'error': err}
            else:
                self.cancel()
        elif self.state == 'detour':
            self.back_from = None            # a return trip no longer matches the list
        self.mission, self.mission_idx = pts, 0
        self.write_log({'t': time.time(), 'kind': 'update_coordinates',
                        'waypoints': [list(p) for p in pts]})
        return {**out, 'ok': True, 'waypoints': [list(p) for p in pts],
                'next_idx': 0, 'state': self.state}

    def get_landmarks(self, req=None):
        return {'req': req, 'kind': 'landmarks', 'ok': True, 'landmarks': self.landmark_dicts()}

    def update_landmarks(self, items, req=None):
        """Replace the whole landmark database and save it. An empty list switches the
        commander to 'new object' mode."""
        out = {'req': req, 'kind': 'landmarks'}
        try:
            lms = parse_landmarks(items)
        except (KeyError, TypeError, ValueError) as e:
            return {**out, 'ok': False, 'error': f'bad landmarks: {e!r}'}
        self.landmarks = lms
        saved = self.save_landmarks()
        self.write_log({'t': time.time(), 'kind': 'update_landmarks',
                        'landmarks': self.landmark_dicts(), 'saved': saved})
        return {**out, 'ok': True, 'landmarks': self.landmark_dicts(), 'saved': saved}

    def obs_noise(self, z, q, pose, var_yaw, sigma_k):
        """2x2 map-frame noise of an object position measured at range z: depth noise along
        the line of sight, sideways noise (pixel error plus heading error times range), and
        the landmark's own mapped uncertainty."""
        b = math.atan2(q[1] - pose[1], q[0] - pose[0])
        a = np.array([math.cos(b), math.sin(b)])           # line of sight
        p = np.array([-a[1], a[0]])                        # sideways
        s_a = max(OBS_RANGE_FRAC * z, 0.02)
        s_p2 = OBS_LATERAL ** 2 + z * z * var_yaw
        return s_a ** 2 * np.outer(a, a) + s_p2 * np.outer(p, p) + sigma_k ** 2 * np.eye(2)

    def new_object(self, meas, cov):
        """Landmark database is empty: there is nothing to match against, so there is no
        pose update. The detection is logged as a new object together with its position
        distribution, N(q, Sigma + R): the robot's own uncertainty at the time of the frame
        plus the measurement noise."""
        out = {'landmark': None, 'new_object': True}
        if cov is None:
            out['object_cov'] = None
            return out
        q, z, pose = np.array(meas['q']), meas['distance'], meas['pose']
        C = cov['cov_xy'] + self.obs_noise(z, q, pose, cov['var_yaw'], 0.0)
        out.update({'object_mean': q.tolist(), 'object_cov': C.tolist(),
                    'object_std': [float(v) for v in np.sqrt(np.diag(C))]})
        return out

    def match_landmark(self, label, meas, cov):
        """Does this detection correspond to a landmark we expect? A landmark matches if it has
        the same label and q falls inside its gate (Mahalanobis, or a plain radius when there
        is no covariance). Only a unique match is tagged and only then does the Bayesian
        update run. No match, or more than one, means no computation."""
        q, z, pose = np.array(meas['q']), meas['distance'], meas['pose']
        Sigma = cov['cov_xy'] + 1e-9 * np.eye(2) if cov else None
        var_yaw = cov['var_yaw'] if cov else 0.0
        cands = []
        for lm in self.landmarks:
            if lm['label'] != label.lower():
                continue
            R = self.obs_noise(z, q, pose, var_yaw, lm['sigma'])
            d = q - lm['xy']
            if Sigma is None:
                m2, ok = float(d @ d), bool(np.hypot(*d) <= MATCH_RADIUS)
            else:
                try:
                    m2 = float(d @ np.linalg.solve(Sigma + R, d))
                except np.linalg.LinAlgError:
                    continue
                ok = m2 <= GATE_CHI2_2D
            if ok:
                cands.append((m2, lm, R))
        if not cands:
            return {'landmark': None}
        cands.sort(key=lambda c: c[0])
        if len(cands) > 1:                                  # can't tell which one it is: skip
            return {'landmark': None, 'ambiguous': [c[1]['id'] for c in cands]}
        m2, lm, R = cands[0]
        out = {'landmark': lm['id'], 'm_k': lm['xy'].tolist()}
        out.update(self.infer(q, lm['xy'], R, cov, mu=pose[:2]))
        return out

    def on_image(self, msg):
        now = time.monotonic()
        if now - self.last_img < IMG_MIN_PERIOD:
            return
        self.last_img = now
        if 'jpeg' not in msg.format.lower() and not self.warned_format:
            self.warned_format = True
            self.log.warn(f'image format is {msg.format!r}, the Pi expects JPEG')
        raw = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        t = raw
        if abs(t - time.time()) > 3600.0:    # device clock, not wall time
            t = time.time()
        try:
            self.pub.send(struct.pack('<d', t) + bytes(msg.data), flags=zmq.NOBLOCK)
            self.sent[t] = raw               # lets a detection for stamp t find its depth frame
            while len(self.sent) > SENT_KEEP:
                self.sent.popitem(last=False)
        except zmq.Again:
            pass

    def on_depth(self, msg):
        if msg.encoding == '16UC1':
            arr, scale = np.frombuffer(bytes(msg.data), dtype=np.uint16), 0.001    # millimetres
        elif msg.encoding == '32FC1':
            arr, scale = np.frombuffer(bytes(msg.data), dtype=np.float32), 1.0     # metres
        else:
            if not self.warned_depth:
                self.warned_depth = True
                self.log.warn(f'unsupported depth encoding {msg.encoding!r}, no distances')
            return
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self.depth[stamp] = (arr.reshape(msg.height, msg.width), scale)
        while len(self.depth) > DEPTH_KEEP:
            self.depth.popitem(last=False)

    def on_depth_info(self, msg):
        self.dinfo = (msg.k[0], msg.k[2], msg.width)       # fx, cx, image width

    def measure(self, stamp, box):
        """Distance to the object whose normalised box (x1, y1, x2, y2 in 0..1) was seen in
        the frame sent to the Pi at `stamp`. Uses the median depth in a small window at the
        box centre. Returns a dict with 'distance' (m) and, if possible, 'q' (map x, y), or
        {'reason': ...} when it can't be measured. 'frame_stamp' is the camera header stamp of
        the frame: the key that joins a log record to the image messages in the bag."""
        raw = self.sent.get(stamp)
        if raw is None:
            return {'reason': 'frame expired'}
        entry = nearest(self.depth, raw, STAMP_TOL)
        if entry is None:
            return {'frame_stamp': raw, 'reason': 'no depth frame'}
        arr, scale = entry
        h, w = arr.shape
        u = int((box[0] + box[2]) / 2 * (w - 1))
        v = int((box[1] + box[3]) / 2 * (h - 1))
        win = arr[max(0, v - CENTER_HALF):v + CENTER_HALF + 1,
                  max(0, u - CENTER_HALF):u + CENTER_HALF + 1].astype(float) * scale
        win = win[np.isfinite(win) & (win > 0.0)]           # zero = no depth reading
        if win.size == 0:
            return {'frame_stamp': raw, 'reason': 'no depth at centre'}
        z = float(np.median(win))
        out = {'frame_stamp': raw, 'distance': z}
        pose = nearest(self.pose_hist, raw, POSE_TOL)
        out['pose_matched'] = pose is not None
        pose = pose or self.pose                            # fall back to the latest pose
        if self.dinfo and pose:
            fx, cx, iw = self.dinfo
            s = w / iw                                      # intrinsics are for the depth width
            right = float((u - cx * s) * z / (fx * s))      # metres right of the optical axis
            px, py, yaw = pose
            f, l = z, -right                                # forward and left of the camera
            out.update({'offset_right': right, 'pose': [px, py, yaw],
                        'q': [px + f * math.cos(yaw) - l * math.sin(yaw),
                              py + f * math.sin(yaw) + l * math.cos(yaw)]})
        return out

    def write_log(self, rec):
        self.log_f.write(json.dumps(rec) + '\n')

    def log_detections(self, params):
        """One map-log line per detection sent by the Pi for a single frame."""
        stamp = params['stamp']
        cov = self.get_covariance(max_age=2.0)
        for it in params['items']:
            rec = {'t': time.time(), 'kind': 'detection', 'stamp': stamp,
                   'label': it['label'], 'conf': it['conf'], 'box': it['box']}
            meas = self.measure(stamp, it['box'])
            rec.update(meas)
            if cov:
                rec['pose_std_xy'] = list(cov['std_xy'])
                rec['var_yaw'] = cov['var_yaw']
            if 'q' in meas:
                if self.landmarks:
                    rec.update(self.match_landmark(it['label'], meas, cov))
                else:
                    rec.update(self.new_object(meas, cov))
            self.write_log(rec)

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
        skip = 0                                     # drop leading goals the robot is already at
        if self.pose:
            while skip < len(pts) and math.hypot(pts[skip][0] - self.pose[0],
                                                 pts[skip][1] - self.pose[1]) < ARRIVE_TOL:
                skip += 1
        if skip == len(pts):
            return 'error: already there'
        pts = pts[skip:]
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
        self.run_skip = skip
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

    def go_home(self):
        """Retrace the reached waypoints, then the base. A detour: the mission is untouched."""
        if self.base is None:
            return 'error: no base pose yet'
        path = self.path_home()
        return (self.follow(path, 'detour', back_from=self.mission_idx)
                or f'returning to base via {len(path) - 1} waypoints')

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

    # ---- saving the nvblox mesh ----
    def save_mesh(self, reason):
        """Ask nvblox to write its mesh to MESH_DIR. Returns at once with a status string;
        the answer is collected by check_mesh_saves(), so a slow or hung nvblox node can't
        stall the commander's loop."""
        if FilePath is None:
            return 'error: nvblox_msgs not available, mesh not saved'
        try:
            MESH_DIR.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            return f'error: cannot create {MESH_DIR}: {e!r}'
        stem = MESH_DIR / time.strftime('%Y%m%d_%H%M%S')
        sent = []
        for svc, ext in MESH_SAVE.items():
            cli = self.mesh_clients[svc]
            if not cli.service_is_ready():
                self.log.warn(f'{NVBLOX_NODE}/{svc} is not available')
                continue
            req = FilePath.Request()
            req.file_path = f'{stem}{ext}'
            self.mesh_pending.append({'svc': svc, 'path': req.file_path, 'reason': reason,
                                      'fut': cli.call_async(req),
                                      'deadline': time.monotonic() + MESH_TIMEOUT})
            sent.append(req.file_path)
        return f'saving mesh to {", ".join(sent)}' if sent else 'error: nvblox save service not available'

    def check_mesh_saves(self):
        """Collect answers to save requests. Called every loop pass; never blocks."""
        for job in list(self.mesh_pending):
            if job['fut'].done():
                try:
                    ok = bool(getattr(job['fut'].result(), 'success', True))
                    err = None if ok else 'nvblox reported failure'
                except Exception as e:
                    ok, err = False, repr(e)
            elif time.monotonic() > job['deadline']:
                ok, err = False, f'no answer after {MESH_TIMEOUT:g}s (the file may still have been written)'
                try:
                    self.mesh_clients[job['svc']].remove_pending_request(job['fut'])
                except Exception:
                    pass
            else:
                continue
            self.mesh_pending.remove(job)
            (self.log.info if ok else self.log.warn)(
                f"[mesh] {job['path']}: {'saved' if ok else err}")
            self.write_log({'t': time.time(), 'kind': 'mesh_saved', 'reason': job['reason'],
                            'path': job['path'], 'ok': ok, 'error': err})

    def tick(self):
        if self.state == 'idle':
            return
        returning = self.state == 'detour' and self.back_from is not None
        if not self.nav.isTaskComplete():
            fb = self.nav.getFeedback()
            if fb is not None:
                j = self.run_skip + fb.current_waypoint
                if self.state == 'mission':
                    self.mission_idx = self.run_offset + j
                elif returning:
                    # heading for mission[back_from - 1 - j], so the next one going forward is back_from - j
                    self.mission_idx = max(0, self.back_from - j)
            return
        res = self.nav.getResult()
        done = res == TaskResult.SUCCEEDED
        mission_done = done and self.state == 'mission'
        if done:
            if self.state == 'mission':
                self.mission_idx = len(self.mission)
            elif returning:
                self.mission_idx = 0
        self.last_result = f'{self.state}: {getattr(res, "name", res)}'
        self.state = 'idle'
        self.log.info(self.last_result)
        if mission_done and AUTO_RETURN:             # last waypoint reached: head home
            self.log.info(f'[auto-return] {self.go_home()}')
        # the journey is over when a return trip arrives, or the mission finished and no return trip started
        if (done and returning) or (mission_done and self.state == 'idle'):
            self.log.info(f'[journey end] {self.save_mesh("journey end")}')

    # ---- commands ----
    def status(self):
        pose = 'unknown'
        if self.pose:
            x, y, yaw = self.pose
            pose = f'({x:.2f}, {y:.2f}, {math.degrees(yaw):.0f}deg)'
        cov = self.get_covariance()
        std = f'({cov["std_xy"][0]:.2f}, {cov["std_xy"][1]:.2f})m [{cov["source"]}]' if cov else 'n/a'
        return (f'state={self.state} nav2={"up" if self.check_nav2() else "not ready"} '
                f'pose={pose} std_xy={std} mission_left={self.mission[self.mission_idx:]} '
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
                return self.go_home()
            if cmd in ('halt', 'stop'):          # stop in place, mission progress is kept
                self.cancel()
                return f'halted, {len(self.mission) - self.mission_idx} mission waypoints left'
            if cmd == 'resume':                  # back to the original mission
                if self.mission_idx >= len(self.mission):
                    return 'error: no mission to resume'
                return self.run_mission(self.mission_idx)
            if cmd == 'detections':              # labels + boxes from the Pi, logged with depth
                self.log_detections(params)
                return ''
            if cmd in ('get_coordinates', 'update_coordinates', 'get_landmarks', 'update_landmarks'):
                req = params.get('req')
                if cmd == 'get_coordinates':
                    r = self.get_coordinates(req)
                elif cmd == 'update_coordinates':
                    r = self.update_coordinates(params.get('coords'), req)
                elif cmd == 'get_landmarks':
                    r = self.get_landmarks(req)
                else:
                    r = self.update_landmarks(params.get('landmarks'), req)
                self.reply(r)
                return f"{cmd}: {'ok' if r['ok'] else r['error']}"
            if cmd == 'shut down':               # stop moving, save the mesh; the commander keeps running
                self.cancel()
                return self.save_mesh('shut down')
            if cmd == 'vlm':                     # text the Pi's VLM produced (observe / look / summary)
                self.write_log({'t': time.time(), 'kind': 'vlm_' + str(params.get('kind')),
                                'from': params.get('from'), 'stamp': params.get('stamp'),
                                'frame_stamp': self.sent.get(params.get('stamp')),
                                'prompt': params.get('prompt'), 'text': params.get('text'),
                                'pose': list(self.pose) if self.pose else None})
                return ''
            if cmd == 'describe':                # a description was requested on the Pi
                self.write_log({'t': time.time(), 'kind': 'describe_request',
                                'from': params.get('from'), 'stamp': params.get('stamp'),
                                'frame_stamp': self.sent.get(params.get('stamp')),
                                'pose': list(self.pose) if self.pose else None})
                return 'describe request logged'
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
            if msg.get('cmd') not in ('heartbeat', 'detections'):   # too frequent to print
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
                self.check_mesh_saves()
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
            try:
                self.log_f.close()
            except Exception:
                pass
            rclpy.try_shutdown()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--no-images', action='store_true')
    ap.add_argument('--ip', default='*')
    a = ap.parse_args()
    Commander(ip=a.ip, images=not a.no_images).run()