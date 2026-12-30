"""
Phone dashboard: live video, a stop button, and manual driving.

Start it with: python3 robot_detector.py --dashboard

Only devices on the home network can connect, and they need the PIN. The
connection isn't encrypted, so don't open this port to the internet.
"""

import hmac
import ipaddress
import json
import os
import secrets
import socket
import threading
import time
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

PORT = 8080
PIN_FILE = os.path.expanduser('~/.config/robot-dashboard/pin')
SESSION_HOURS = 12
MAX_WRONG_PINS = 5       # Then nobody can log in for LOCKOUT seconds
LOCKOUT = 60
COMMAND_LIFETIME = 0.4   # Manual driving stops if the phone goes quiet this long
VIDEO_FPS = 10
MAX_VIEWERS = 4
MODES = ('stopped', 'auto', 'explore', 'manual')  # auto = follow me
MOVES = ('forward', 'back', 'left', 'right', 'turn_left', 'turn_right')
PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dashboard.html')


def load_pin():
    """Read the PIN, or make one up the first time"""
    try:
        with open(PIN_FILE) as f:
            pin = f.read().strip()
        if pin:
            return pin
    except FileNotFoundError:
        pass
    pin = f"{secrets.randbelow(10**6):06d}"
    os.makedirs(os.path.dirname(PIN_FILE), mode=0o700, exist_ok=True)
    with os.fdopen(os.open(PIN_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), 'w') as f:
        f.write(pin + '\n')
    return pin


class Dashboard:
    """Shared between the robot's main loop and the web server"""

    def __init__(self, car, port=PORT, pin=None, log=None):
        self.car = car
        self.log = log
        self.pin = pin or load_pin()
        self.lock = threading.Lock()
        self.new_frame = threading.Condition()
        self.frame = None
        self.frame_id = 0
        self.viewers = 0
        self.mode = 'stopped'
        self.move = None
        self.fast = False
        self.move_time = 0
        self.status = {}
        self.sessions = {}       # token -> [expiry, last command number]
        self.wrong_pins = 0
        self.locked_until = 0
        self.car.halt()

        handler = type('Handler', (Handler,), {'dashboard': self})
        self.server = ThreadingHTTPServer(('0.0.0.0', port), handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    # --- used by the robot's main loop ---

    def current_move(self):
        """The button being held on the phone: (move, fast), or (None, False)"""
        with self.lock:
            if self.move and time.monotonic() - self.move_time < COMMAND_LIFETIME:
                return self.move, self.fast
            return None, False

    def publish(self, frame, **status):
        with self.new_frame:
            self.frame = frame
            self.frame_id += 1
            self.status = status
            self.new_frame.notify_all()

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    # --- used by the web server ---

    def set_mode(self, mode):
        with self.lock:
            # Halt first: this works even if the main loop is busy or frozen
            self.car.halt()
            self.move = None
            self.mode = mode
            if mode != 'stopped':
                self.car.release()

    def set_move(self, session, number, move, fast):
        with self.lock:
            # Messages can arrive out of order: never let an old one undo a newer one
            if number <= session[1]:
                return
            session[1] = number
            self.move = move
            self.fast = fast
            self.move_time = time.monotonic()

    def log_in(self, pin):
        """Return a session token, or None if the PIN is wrong or locked out"""
        with self.lock:
            now = time.monotonic()
            if now < self.locked_until:
                return None
            if not hmac.compare_digest(pin.encode(), self.pin.encode()):
                self.wrong_pins += 1
                if self.wrong_pins >= MAX_WRONG_PINS:
                    self.wrong_pins = 0
                    self.locked_until = now + LOCKOUT
                return None
            self.wrong_pins = 0
            self.sessions = {t: s for t, s in self.sessions.items() if s[0] > now}
            token = secrets.token_urlsafe(32)
            self.sessions[token] = [now + SESSION_HOURS * 3600, 0]
            return token

    def session(self, token):
        with self.lock:
            session = self.sessions.get(token)
            return session if session and session[0] > time.monotonic() else None


class Handler(BaseHTTPRequestHandler):
    dashboard = None
    timeout = 20

    def log_message(self, *args):
        pass

    def allowed(self):
        address = ipaddress.ip_address(self.client_address[0])
        if address.is_private or address.is_loopback:
            return True
        self.send_error(403)
        return False

    def get_session(self):
        cookie = SimpleCookie(self.headers.get('Cookie', ''))
        return self.dashboard.session(cookie['robot'].value) if 'robot' in cookie else None

    def reply(self, code, body, kind='application/json', headers=()):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Frame-Options', 'DENY')
        for name, value in headers:
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self.allowed():
            return
        if self.path == '/':
            with open(PAGE, 'rb') as f:
                self.reply(200, f.read(), 'text/html; charset=utf-8')
        elif self.path not in ('/status', '/video', '/drives', '/drives.csv'):
            self.reply(404, {'error': 'not found'})
        elif not self.get_session():
            self.reply(401, {'error': 'log in'})
        elif self.path == '/status':
            self.reply(200, {'mode': self.dashboard.mode, **self.dashboard.status})
        elif self.path == '/video':
            self.send_video()
        elif not self.dashboard.log:
            self.reply(404, {'error': 'no drive log'})
        elif self.path == '/drives':
            self.reply(200, self.dashboard.log.recent())
        else:
            self.reply(200, self.dashboard.log.csv_bytes(), 'text/csv; charset=utf-8',
                       [('Content-Disposition', 'attachment; filename="robot-drives.csv"')])

    def do_POST(self):
        if not self.allowed():
            return
        # Other websites can't send this header, so they can't drive the robot
        if self.headers.get('X-Robot') != '1':
            return self.reply(403, {'error': 'not allowed'})
        try:
            length = int(self.headers.get('Content-Length', 0))
            if not 0 <= length <= 1000:
                raise ValueError
            data = json.loads(self.rfile.read(length) or b'{}')
            if not isinstance(data, dict):
                raise ValueError
        except ValueError:
            return self.reply(400, {'error': 'bad request'})

        if self.path == '/login':
            token = self.dashboard.log_in(str(data.get('pin', '')))
            if not token:
                time.sleep(0.5)
                return self.reply(401, {'error': 'Wrong PIN, or too many tries. '
                                                 'Wait a minute and try again.'})
            return self.reply(200, {'ok': True}, headers=[
                ('Set-Cookie', f'robot={token}; HttpOnly; SameSite=Strict; Path=/; '
                               f'Max-Age={SESSION_HOURS * 3600}')])

        session = self.get_session()
        if not session:
            return self.reply(401, {'error': 'log in'})
        if self.path == '/mode' and data.get('mode') in MODES:
            self.dashboard.set_mode(data['mode'])
        elif (self.path == '/move' and data.get('move') in MOVES + (None,)
              and type(data.get('n')) is int):
            self.dashboard.set_move(session, data['n'], data['move'], data.get('fast') is True)
        else:
            return self.reply(400, {'error': 'bad request'})
        self.reply(200, {'ok': True})

    def send_video(self):
        dashboard = self.dashboard
        with dashboard.lock:
            if dashboard.viewers >= MAX_VIEWERS:
                return self.reply(503, {'error': 'too many viewers'})
            dashboard.viewers += 1
        try:
            self.send_response(200)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            last = 0
            while True:
                started = time.monotonic()
                with dashboard.new_frame:
                    dashboard.new_frame.wait_for(lambda: dashboard.frame_id != last, timeout=2)
                    if dashboard.frame_id == last:
                        continue
                    frame, last = dashboard.frame, dashboard.frame_id
                ok, picture = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
                data = picture.tobytes()
                self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '
                                 + str(len(data)).encode() + b'\r\n\r\n' + data + b'\r\n')
                time.sleep(max(0, 1 / VIDEO_FPS - (time.monotonic() - started)))
        except OSError:
            pass  # The phone closed the page
        finally:
            self.close_connection = True
            with dashboard.lock:
                dashboard.viewers -= 1


def home_address():
    """This Pi's address on the home network"""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(('192.168.255.255', 1))  # Doesn't send anything
            return s.getsockname()[0]
        except OSError:
            return socket.gethostname() + '.local'
