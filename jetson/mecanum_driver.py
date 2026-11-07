#!/usr/bin/env python3
"""
Mecanum chassis driver: TwistStamped -> four wheel speeds, via Hiwonder's SDK.

  python3 mecanum_driver.py --identify           spin each motor ID, you say which wheel moved; prints the exact --ids/--signs
  python3 mecanum_driver.py --test-wheels        spin each named wheel alone (no ROS), to verify --ids/--signs
  python3 mecanum_driver.py                      DRY RUN: prints what it would send, touches no hardware
  python3 mecanum_driver.py --hardware           drives the wheels from /cmd_vel_test (private topic)
  python3 mecanum_driver.py --hardware --nav     drives the wheels from /cmd_vel (Nav2)

Options: --ids / --signs (default to MOTOR_IDS / MOTOR_SIGNS below)  --port /dev/ttyACM0  --max-rps 1.4
Wheel order everywhere is: front-left, front-right, rear-left, rear-right.
Needs ros_robot_controller_sdk.py (Hiwonder's file) next to this one, plus pyserial.
"""
import argparse
import math
import sys
import time

try:
    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import TwistStamped
except ImportError:          # --test-wheels does not need ROS
    rclpy = None
    Node = object
    TwistStamped = None

# ---- chassis geometry: PLACEHOLDERS, measure yours ---------------------------
WHEEL_RADIUS = 0.0485   # m   TODO
LX = 0.08               # m   TODO half the distance between front and rear axles
LY = 0.09               # m   TODO half the distance between left and right wheels
TIMEOUT = 0.4           # s without a command -> stop

# ---- motor wiring: confirmed on this robot (override with --ids / --signs) ----------
MOTOR_IDS = (1, 2, 3, 4)        # SDK motor ids for front-left, front-right, rear-left, rear-right
MOTOR_SIGNS = (1, 1, -1, -1)    # +1/-1 per motor so that a positive wheel speed drives that wheel forward
WHEEL_NAMES = ('front-left', 'front-right', 'rear-left', 'rear-right')


def mecanum_rps(vx, vy, wz):
    """Body twist (x fwd m/s, y left m/s, z ccw rad/s) -> (fl, fr, rl, rr) in rotations/s."""
    k = LX + LY
    c = 1.0 / (2.0 * math.pi * WHEEL_RADIUS)
    return ((vx - vy - k * wz) * c,
            (vx + vy + k * wz) * c,
            (vx + vy - k * wz) * c,
            (vx - vy + k * wz) * c)


def limit(wheels, max_rps):
    """Scale all wheels together so none exceeds max_rps (keeps the direction of travel)."""
    peak = max(abs(w) for w in wheels)
    if peak <= max_rps or peak == 0.0:
        return list(wheels)
    return [w * max_rps / peak for w in wheels]


class DummyTransport:
    def __init__(self):
        self.last = None
        self.last_print = 0.0

    def send(self, wheels):
        now = time.monotonic()
        stopping = all(w == 0.0 for w in wheels)
        changed = self.last is None or any(abs(a - b) > 0.01 for a, b in zip(wheels, self.last))
        if changed and (stopping or now - self.last_print > 0.2):
            print('wheels rps fl={:+.3f} fr={:+.3f} rl={:+.3f} rr={:+.3f}'.format(*wheels), flush=True)
            self.last = list(wheels)
            self.last_print = now

    def stop(self):
        self.send([0.0] * 4)

    close = stop


class SdkTransport:
    def __init__(self, port, ids, signs):
        from ros_robot_controller_sdk import Board    # late import: dry run needs no pyserial
        self.ids, self.signs = ids, signs
        self.board = Board(port)
        self.board.enable_reception()                 # keeps the board's reports drained
        self.stop()

    def send(self, wheels):
        self.board.set_motor_speed(
            [[i, float(w * s)] for i, s, w in zip(self.ids, self.signs, wheels)])

    def stop(self):
        self.send([0.0] * 4)

    close = stop


class Driver(Node):
    def __init__(self, transport, topic, max_rps):
        super().__init__('chassis_driver')
        self.t = transport
        self.max_rps = max_rps
        self.last_cmd = None
        self.moving = False
        self.create_subscription(TwistStamped, topic, self.on_cmd, 10)
        self.create_timer(0.05, self.watchdog)
        self.get_logger().info(f'listening on {topic}, max {max_rps} rps per wheel')

    def on_cmd(self, msg):
        tw = msg.twist
        wheels = limit(mecanum_rps(tw.linear.x, tw.linear.y, tw.angular.z), self.max_rps)
        self.t.send(wheels)
        self.last_cmd = time.monotonic()
        self.moving = any(w != 0.0 for w in wheels)

    def watchdog(self):
        if self.last_cmd is None or not self.moving:
            return
        if time.monotonic() - self.last_cmd > TIMEOUT:
            self.t.stop()
            self.moving = False
            self.get_logger().warn(f'no command for {TIMEOUT}s, motors stopped')


def test_wheels(args, ids, signs):
    from ros_robot_controller_sdk import Board
    print('\nWHEELS MUST BE OFF THE GROUND. Each wheel spins alone for 1 s at '
          f'{args.test_rps} rps (x its sign). Motor switch on, battery connected.')
    input('Press Enter to start, Ctrl-C to abort: ')
    board = Board(args.port)
    board.enable_reception()
    time.sleep(0.5)
    try:
        for name, mid, sgn in zip(WHEEL_NAMES, ids, signs):
            print(f'\n-> "{name}" = motor id {mid}, sign {sgn:+.0f}: spinning now')
            board.set_motor_speed([[mid, float(args.test_rps * sgn)]])
            time.sleep(1.0)
            board.set_motor_speed([[mid, 0.0]])
            time.sleep(1.5)
        print('\nFor each name above: which PHYSICAL wheel moved, and did it turn so the '
              'robot would go FORWARD or BACKWARD?')
    finally:
        board.set_motor_speed([[i, 0.0] for i in ids])


def identify_wheels(args):
    """Spin motor ids 1-4 one at a time; the user says which wheel moved and which way."""
    from ros_robot_controller_sdk import Board
    aliases = {'fl': 'fl', 'frontleft': 'fl', 'fr': 'fr', 'frontright': 'fr',
               'rl': 'rl', 'rearleft': 'rl', 'rr': 'rr', 'rearright': 'rr'}
    print('\nWHEELS MUST BE OFF THE GROUND. Each motor id spins alone for 1 s at '
          f'{args.test_rps} rps. Motor switch on, battery connected.')
    print('Describe wheels as seen from BEHIND the robot, looking the way the camera points:')
    print('  fl = front-left, fr = front-right, rl = rear-left, rr = rear-right')
    print('"forward" = the wheel turns so the robot would drive toward the camera.')
    input('Press Enter to start, Ctrl-C to abort: ')
    board = Board(args.port)
    board.enable_reception()
    time.sleep(0.5)
    found = {}                                   # wheel name -> (motor id, sign)
    try:
        for mid in (1, 2, 3, 4):
            spin = True
            while True:
                if spin:
                    print(f'\n-> spinning motor id {mid} now')
                    board.set_motor_speed([[mid, float(args.test_rps)]])
                    time.sleep(1.0)
                    board.set_motor_speed([[mid, 0.0]])
                    spin = False
                ans = input('   Which wheel moved? (fl / fr / rl / rr, or "again"): ')
                ans = ans.strip().lower().replace('-', '').replace(' ', '')
                if ans == 'again':
                    spin = True
                    continue
                if ans not in aliases:
                    print('   not recognised, type fl, fr, rl, rr or again')
                    continue
                name = aliases[ans]
                if name in found:
                    print(f'   {name} was already assigned to motor id {found[name][0]}; '
                          'each wheel moves for exactly one id. Type again to repeat the spin.')
                    continue
                sign = None
                while sign is None:
                    d = input('   Did it turn FORWARD or BACKWARD? (f / b): ').strip().lower()
                    if d in ('f', 'forward'):
                        sign = 1
                    elif d in ('b', 'back', 'backward'):
                        sign = -1
                    else:
                        print('   type f or b')
                found[name] = (mid, sign)
                break
    finally:
        board.set_motor_speed([[i, 0.0] for i in (1, 2, 3, 4)])
    order = ('fl', 'fr', 'rl', 'rr')
    ids = ','.join(str(found[n][0]) for n in order)
    signs = ','.join(str(found[n][1]) for n in order)
    print('\nmotor id -> wheel, forward sign:')
    for n in order:
        print(f'  {n}: id {found[n][0]}, sign {found[n][1]:+d}')
    print('\nUse these:')
    print(f'  --ids {ids} --signs {signs}')
    print('Then check with manual_control.py: w = all wheels forward, a = strafe left, q = rotate left.')


def parse_csv(text, n, cast, what):
    vals = [cast(x) for x in text.split(',')]
    if len(vals) != n:
        sys.exit(f'--{what} needs {n} comma-separated values, got {len(vals)}')
    return vals


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('--hardware', action='store_true', help='drive the real wheels')
    ap.add_argument('--nav', action='store_true', help='listen on /cmd_vel (Nav2) instead of /cmd_vel_test')
    ap.add_argument('--test-wheels', action='store_true', help='spin each wheel alone, then exit')
    ap.add_argument('--identify', action='store_true', help='find the right --ids/--signs interactively, then exit')
    ap.add_argument('--port', default='/dev/ttyACM0')
    ap.add_argument('--ids', default=','.join(map(str, MOTOR_IDS)),
                    help='motor ids for fl,fr,rl,rr (default: %(default)s)')
    ap.add_argument('--signs', default=','.join(map(str, MOTOR_SIGNS)),
                    help='+1/-1 per motor so positive = forward (default: %(default)s)')
    ap.add_argument('--max-rps', type=float, default=1.4, help='per-wheel limit (manual: rated 85 rpm = 1.42 rps)')
    ap.add_argument('--test-rps', type=float, default=0.3)
    # argparse mistakes a value like "-1,1,-1,1" for an option; glue it to its flag so both
    # "--signs -1,1,-1,1" and "--signs=-1,1,-1,1" work
    argv, fixed, i = sys.argv[1:], [], 0
    while i < len(argv):
        if argv[i] in ('--signs', '--ids') and i + 1 < len(argv) and argv[i + 1].startswith('-'):
            fixed.append(f'{argv[i]}={argv[i + 1]}')
            i += 2
        else:
            fixed.append(argv[i])
            i += 1
    args, ros_args = ap.parse_known_args(fixed)

    if args.identify:
        identify_wheels(args)
        return

    ids = parse_csv(args.ids, 4, int, 'ids')
    signs = parse_csv(args.signs, 4, float, 'signs')

    if args.test_wheels:
        test_wheels(args, ids, signs)
        return
    if rclpy is None:
        sys.exit('rclpy not found: source your ROS 2 setup.bash first')

    topic = '/cmd_vel' if args.nav else '/cmd_vel_test'
    if args.hardware and args.nav:
        print('Driving the real wheels from Nav2 (/cmd_vel).', flush=True)

    rclpy.init(args=[sys.argv[0]] + ros_args)
    transport = SdkTransport(args.port, ids, signs) if args.hardware else DummyTransport()
    node = Driver(transport, topic, args.max_rps)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        transport.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
