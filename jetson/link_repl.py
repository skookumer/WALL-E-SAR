import sys
import threading
import time
from jetson_link import JetsonLink

link = JetsonLink(sys.argv[1] if len(sys.argv) > 1 else '127.0.0.1')


def frames():
    n = 0
    while True:
        jpg = link.get()
        if jpg is None:
            time.sleep(0.02)
            continue
        n += 1
        if n % 10 == 0:
            with open('latest.jpg', 'wb') as f:
                f.write(jpg)
            print(f'[frame {n}, stamp {link.last_stamp:.2f}]')


threading.Thread(target=frames, daemon=True).start()
print('go x y; x y | add x y | explore north|south|east|west | stop | status | heartbeat')
while True:
    try:
        line = input('> ').strip()
    except EOFError:
        break
    verb, _, rest = line.partition(' ')
    try:
        if verb == 'go':
            pts = [[float(v) for v in c.split()] for c in rest.split(';') if c.strip()]
            link.send('go', {'waypoints': pts})
        elif verb == 'add':
            x, y = rest.split()
            link.send('add', {'x': float(x), 'y': float(y)})
        elif verb == 'explore':
            link.send('explore', {'direction': rest.strip()})
        elif verb in ('stop', 'status', 'heartbeat'):
            link.send(verb)
        elif verb:
            print('unknown')
    except ValueError as e:
        print(f'bad input: {e}')
