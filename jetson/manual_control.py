#!/usr/bin/env python3
"""
Keyboard manual control for the mecanum base. Publishes TwistStamped; run the driver alongside:

  terminal 1:  python3 mecanum_driver.py --hardware      (do NOT pass a low --max-rps: it caps the speed)
  terminal 2:  python3 manual_control.py                 (needs a real terminal: docker exec -it ...)

It publishes on /cmd_vel_test, the driver's private topic, so Nav2 cannot interfere. Do NOT run the
driver with --nav at the same time.

  w / s   forward / backward          a / d   strafe left / right
  q / e   rotate left / right (ccw / cw)
  space   stop                        x or Ctrl-C   quit (sends zeros)

SPEED IS FIXED: a key press commands the full --speed / --turn immediately, with no ramp and no
speed steps. Change the values with the flags (defaults: 0.40 m/s, 2.00 rad/s).

DEADMAN: the robot only moves while a movement key keeps arriving. Hold a key and the terminal's key
repeat keeps it going; let go and the robot stops after --hold seconds. Terminals send only the LAST key
pressed, so combined moves (forward + strafe) are not possible. Arrow keys, + / -, and any unknown key
stop the robot. Caps Lock makes the letters unrecognised, which also stops it.
"""
import argparse
import os
import select
import sys
import termios
import time
import tty

# key -> (vx, vy, wz) direction. +x forward, +y left, +wz counter-clockwise (REP-103).
KEYS = {'w': (1, 0, 0), 's': (-1, 0, 0), 'a': (0, 1, 0), 'd': (0, -1, 0),
        'q': (0, 0, 1), 'e': (0, 0, -1)}
LEGEND = '''  w / s  forward / backward     a / d  strafe left / right     q / e  rotate left / right
  space  stop                   x or Ctrl-C  quit
  Hold a key to move; let go and the robot stops. Only one key at a time. Speed is fixed.'''
# typo guard: refuse values above these (the motors top out near 0.43 m/s with the driver's default
# wheel radius). Raise them here if you really mean it.
SANITY_LIN, SANITY_ANG = 0.5, 3.0


def velocity_for(key, last_time, now, hold, lin, ang):
    """(vx, vy, wz) for the held key, or zeros if no key / the hold window has passed."""
    if key not in KEYS or now - last_time > hold:
        return 0.0, 0.0, 0.0
    dx, dy, dw = KEYS[key]
    return dx * lin, dy * lin, dw * ang


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('--topic', default='/cmd_vel_test')
    ap.add_argument('--speed', type=float, default=0.40, help='linear speed while a key is held, m/s')
    ap.add_argument('--turn', type=float, default=2.0, help='rotation speed while a key is held, rad/s')
    ap.add_argument('--hold', type=float, default=0.5,
                    help='seconds a key keeps the robot moving after its last repeat')
    args, ros_args = ap.parse_known_args()

    if not 0.0 < args.speed <= SANITY_LIN or not 0.0 < args.turn <= SANITY_ANG:
        sys.exit(f'--speed must be in (0, {SANITY_LIN}] m/s and --turn in (0, {SANITY_ANG}] rad/s '
                 f'(got {args.speed}, {args.turn}). Edit SANITY_LIN / SANITY_ANG if that is intentional.')
    if not sys.stdin.isatty():
        sys.exit('manual_control.py needs an interactive terminal (docker exec -it ...).')

    import rclpy
    from geometry_msgs.msg import TwistStamped
    from rclpy.node import Node

    lin, ang = args.speed, args.turn

    rclpy.init(args=[sys.argv[0]] + ros_args)
    node = Node('manual_control')
    pub = node.create_publisher(TwistStamped, args.topic, 10)

    def send(vx, vy, wz):
        m = TwistStamped()
        m.header.stamp = node.get_clock().now().to_msg()
        m.header.frame_id = 'base_link'
        m.twist.linear.x, m.twist.linear.y, m.twist.angular.z = float(vx), float(vy), float(wz)
        pub.publish(m)

    print(LEGEND)
    print(f'publishing on {args.topic}; FIXED speed {lin:.2f} m/s, {ang:.2f} rad/s, applied instantly; '
          'no movement until you press a key\n')
    if node.count_subscribers(args.topic) == 0:
        print('WARNING: nothing is subscribed to', args.topic,
              '- is mecanum_driver.py running with --hardware (and without --nav)?\n')

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    key, key_time, last_pub = None, 0.0, 0.0
    try:
        tty.setcbreak(fd)                      # keeps Ctrl-C working
        while rclpy.ok():
            ready, _, _ = select.select([fd], [], [], 0.02)
            if ready:
                ch = os.read(fd, 1).decode(errors='ignore')
                if ch == '\x1b':               # arrow keys etc.: swallow the sequence and stop
                    time.sleep(0.01)
                    while select.select([fd], [], [], 0)[0]:
                        os.read(fd, 16)
                    key = None
                elif ch == 'x':
                    break
                elif ch in KEYS:
                    key, key_time = ch, time.monotonic()
                else:                          # space, + / -, anything unknown: stop
                    key = None
                last_pub = 0.0                 # publish right away, do not wait for the next tick
            now = time.monotonic()
            if now - last_pub >= 0.05:         # otherwise 20 Hz
                vx, vy, wz = velocity_for(key, key_time, now, args.hold, lin, ang)
                send(vx, vy, wz)
                last_pub = now
                subs = node.count_subscribers(args.topic)
                sys.stdout.write(f'\rvx={vx:+.2f} vy={vy:+.2f} wz={wz:+.2f} | fixed {lin:.2f} m/s '
                                 f'{ang:.2f} rad/s | subscribers={subs}   ')
                sys.stdout.flush()
            rclpy.spin_once(node, timeout_sec=0.0)
    except KeyboardInterrupt:
        pass
    finally:
        for _ in range(5):                     # make sure the driver sees a stop
            send(0.0, 0.0, 0.0)
            time.sleep(0.05)
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        print('\nstopped.')
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
