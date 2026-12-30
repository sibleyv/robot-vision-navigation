"""
Saves what the robot does as CSV files, which open in Excel or Google Sheets.

In ~/robot-logs:
  drives.csv             one line per drive: how long, how many turns, and so on
  details-<date>.csv     every decision during one run of the program

The oldest details are deleted when they take up more than MAX_DETAILS_MB.
avoided/ has a picture of each thing on the floor it moved away from, and of each
"person" it decided was furniture, to check for false alarms. Only the latest
MAX_PICTURES are kept. If saving fails, the robot keeps driving without a log.
"""

import csv
import glob
import os
import time

import cv2

FOLDER = os.path.expanduser('~/robot-logs')
MAX_DETAILS_MB = 20      # A minute of driving takes about 0.01 MB
MAX_PICTURES = 200       # About 10 MB
SHORTEST_DRIVE = 3       # Don't save drives shorter than this (seconds)
SAVE_EVERY = 5           # Seconds between writes, to go easy on the SD card
MODE_NAMES = {'auto': 'Follow me', 'explore': 'Explore', 'manual': 'Drive it'}

DRIVE_COLUMNS = ['date', 'time', 'mode', 'seconds', 'seconds_moving', 'seconds_seeing_person',
                 'sidesteps', 'turns', 'looked_for_space', 'got_stuck', 'lost_person',
                 'found_person']
DETAIL_COLUMNS = ['time', 'mode', 'action', 'about', 'direction', 'distance_ft', 'person_ft',
                  'person_reach', 'person_near', 'floor_ft', 'note']


def feet(cm):
    return '' if cm is None else round(cm / 30.48, 1)


class DriveLog:
    def __init__(self, folder=FOLDER):
        self.folder = folder
        self.working = True
        self.file = None
        self.saved_at = 0
        self.mode = None
        self.drive = None

    def attempt(self, job, *args):
        """Do something with files. Trouble there must never stop the robot"""
        if not self.working:
            return
        try:
            job(*args)
        except (OSError, ValueError) as error:
            self.working = False
            print(f"Can't save the drive log, so it's off for now: {error}")

    # --- called from the main loop ---

    def set_mode(self, mode):
        """A drive lasts from picking a mode until picking another one or stopping"""
        self.attempt(self._end_drive)
        self.mode = mode
        self.drive = None
        if mode in MODE_NAMES:
            self.drive = dict.fromkeys(DRIVE_COLUMNS, 0)
            self.drive.update(date=time.strftime('%Y-%m-%d'), time=time.strftime('%H:%M:%S'),
                              mode=MODE_NAMES[mode])
            self.started = self.last_tick = time.monotonic()
            self.searching = False

    def tick(self, moving, person=False):
        """Count time. Call this once per picture"""
        if self.drive is None:
            return
        now = time.monotonic()
        passed, self.last_tick = now - self.last_tick, now
        self.drive['seconds_moving'] += passed * bool(moving)
        self.drive['seconds_seeing_person'] += passed * bool(person)

    def action(self, action, about, direction, **details):
        """Something changed, or it made a one-time move"""
        if self.drive is None:
            return
        drive = self.drive
        drive['sidesteps'] += action == 'SIDESTEP'
        drive['turns'] += action == 'TURN'
        drive['looked_for_space'] += action == 'SURVEY'
        drive['got_stuck'] += action == 'REORIENT'
        if not self.searching and (action in ('CHASE', 'OPENING')
                                   or about == 'lost the person' and action == 'TURN'):
            drive['lost_person'] += 1
            self.searching = True
        elif action == 'FOLLOW' and self.searching:
            drive['found_person'] += 1
            self.searching = False
        self._detail(action=action, about=about or '', direction=direction or '', **details)

    def note(self, text):
        if self.drive is not None:
            self._detail(note=text.lstrip('→ ').strip())

    def picture(self, frame, action):
        """Save what the camera saw when it moved away from something"""
        if self.drive is not None:
            self.attempt(self._write_picture, frame, action)

    def close(self):
        self.set_mode(None)
        if self.file:
            self.attempt(self.file.close)
            self.file = None

    # --- files ---

    def _detail(self, **row):
        self.attempt(self._write_detail, row)

    def _write_detail(self, row):
        if self.file is None:
            os.makedirs(self.folder, mode=0o700, exist_ok=True)
            self._delete_old_details()
            name = time.strftime('details-%Y-%m-%d_%H-%M-%S.csv')
            self.file = open(os.path.join(self.folder, name), 'w', newline='')
            self.details = csv.DictWriter(self.file, DETAIL_COLUMNS, restval='')
            self.details.writeheader()
        self.details.writerow({'time': time.strftime('%H:%M:%S'),
                               'mode': MODE_NAMES[self.mode], **row})
        now = time.monotonic()
        if now - self.saved_at > SAVE_EVERY:
            self.file.flush()
            self.saved_at = now

    def _write_picture(self, frame, action):
        folder = os.path.join(self.folder, 'avoided')
        os.makedirs(folder, mode=0o700, exist_ok=True)
        old = sorted(glob.glob(os.path.join(glob.escape(folder), '*.jpg')))
        for path in old[:max(0, len(old) - MAX_PICTURES + 1)]:
            os.remove(path)
        name = f"{time.strftime('%Y-%m-%d_%H-%M-%S')}_{action.lower()}.jpg"
        ok, data = cv2.imencode('.jpg', frame)
        if ok:
            with open(os.path.join(folder, name), 'wb') as f:
                f.write(data.tobytes())

    def _delete_old_details(self):
        files = sorted(glob.glob(os.path.join(glob.escape(self.folder), 'details-*.csv')))
        total = sum(os.path.getsize(f) for f in files)
        while files and total > MAX_DETAILS_MB * 1e6:
            oldest = files.pop(0)
            total -= os.path.getsize(oldest)
            os.remove(oldest)

    def _end_drive(self):
        if self.drive is None:
            return
        seconds = time.monotonic() - self.started
        if seconds >= SHORTEST_DRIVE:
            self.drive['seconds'] = seconds
            row = {k: round(v) if isinstance(v, float) else v for k, v in self.drive.items()}
            os.makedirs(self.folder, mode=0o700, exist_ok=True)
            path = os.path.join(self.folder, 'drives.csv')
            new = not os.path.exists(path) or os.path.getsize(path) == 0
            with open(path, 'a', newline='') as f:
                writer = csv.DictWriter(f, DRIVE_COLUMNS)
                if new:
                    writer.writeheader()
                writer.writerow(row)
        if self.file:
            self.file.flush()

    # --- for the dashboard ---

    def csv_bytes(self):
        try:
            with open(os.path.join(self.folder, 'drives.csv'), 'rb') as f:
                return f.read()
        except OSError:
            return (','.join(DRIVE_COLUMNS) + '\r\n').encode()

    def recent(self, count=5):
        """The last few drives (newest first), and totals for all of them"""
        rows = list(csv.DictReader(self.csv_bytes().decode('utf-8', 'replace').splitlines()))
        def number(row, column):
            try:
                return int(row[column])
            except (KeyError, TypeError, ValueError):
                return 0
        return {'drives': rows[-count:][::-1],
                'total': {'drives': len(rows), 'seconds': sum(number(r, 'seconds') for r in rows)}}
