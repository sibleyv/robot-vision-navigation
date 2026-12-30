"""
Ultrasonic distance sensor that notices when it stops working.

gpiozero keeps returning the last distance if the sensor stops answering, and
waits forever if it never answered. This version returns None instead, so the
robot can stop.
"""

import time
import warnings
from collections import deque
from gpiozero import DistanceSensor, DistanceSensorNoEcho, PWMSoftwareFallback

warnings.filterwarnings("ignore", category=DistanceSensorNoEcho)
warnings.filterwarnings("ignore", category=PWMSoftwareFallback)

TRIGGER_PIN = 27
ECHO_PIN = 22
MAX_DISTANCE = 3.0   # meters
STALE_AFTER = 0.6    # seconds without an echo before a reading is dropped


class _TimedSensor(DistanceSensor):
    last_echo = None
    pings = deque(maxlen=3)  # The last few (time sent, distance in cm)

    def _read(self):
        sent = time.monotonic()
        value = super()._read()
        if value is not None:
            self.last_echo = time.monotonic()
            self.pings.append((sent, value * MAX_DISTANCE * 100))
        return value

    def close(self):
        # Stop the pinging thread first, or it can hit the closed trigger pin
        queue = getattr(self, '_queue', None)
        if queue is not None:
            queue.stop()
        super().close()


class RobotDistanceSensor:
    def __init__(self):
        # The result is the nearest of the last 3 pings (about 0.2 seconds), so
        # the robot reacts to something close on the first ping that sees it
        self.sensor = _TimedSensor(echo=ECHO_PIN, trigger=TRIGGER_PIN,
                                   max_distance=MAX_DISTANCE,
                                   queue_len=3, partial=True)
        self.sensor._queue.average = min

    def get_distance(self, since=None):
        """Distance in cm, or None if the sensor isn't answering.
        
        With since, only counts pings sent after that time (for example, after
        the head turned), and returns None if there aren't any yet.
        """
        last = self.sensor.last_echo
        if last is None or time.monotonic() - last > STALE_AFTER:
            return None
        if since is not None:
            recent = [cm for sent, cm in list(self.sensor.pings) if sent >= since]
            return round(min(recent), 1) if recent else None
        return round(self.sensor.distance * 100, 1)

    def wait_until_ready(self, timeout=3.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self.get_distance() is not None:
                return True
            time.sleep(0.05)
        return False

    def close(self):
        self.sensor.close()
