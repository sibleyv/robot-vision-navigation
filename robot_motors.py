"""
Motor control shared by the robot and the calibration tool.

Direction: some Freenove cars drive backward when told to go forward.
Freenove's manual fixes this by editing their motor.py, but that edit is lost
whenever the kit code is downloaded again, so the setting lives here instead.

Watchdog: the motor board keeps running its last command until it gets a new
one. With a watchdog, the wheels stop if no command arrives for a while, for
example because the camera froze.
"""

import sys
import threading
import time
sys.path.append('/home/vince/Freenove_4WD_Smart_Car_Kit_for_Raspberry_Pi/Code/Server')
import motor

# -1 = motors are reversed on this car, 1 = motors match Freenove's default.
# Use 1 if Freenove's own motor.py has been edited to flip the direction.
MOTOR_DIRECTION = -1


class Car(motor.Ordinary_Car):
    def __init__(self, watchdog=None):
        """watchdog: seconds without a command before the wheels are stopped"""
        super().__init__()
        self._lock = threading.RLock()
        self._moving = False
        self._halted = False
        self._last_command = time.monotonic()
        self._closed = threading.Event()
        self._watchdog = watchdog
        if watchdog:
            threading.Thread(target=self._watch, daemon=True).start()

    def set_motor_model(self, duty1, duty2, duty3, duty4):
        duties = [MOTOR_DIRECTION * d for d in (duty1, duty2, duty3, duty4)]
        with self._lock:
            self._last_command = time.monotonic()
            if self._halted:
                duties = [0, 0, 0, 0]
            # Assume moving until a stop has been fully sent
            self._moving = True
            super().set_motor_model(*duties)
            self._moving = any(duties)

    def halt(self):
        """Stop now and ignore every command until release()"""
        with self._lock:
            self._halted = True
            for attempt in range(5):
                try:
                    self.set_motor_model(0, 0, 0, 0)
                    return
                except OSError as e:
                    print(f"[SAFETY] Stop failed, trying again: {e}")
                    time.sleep(0.02)

    def release(self):
        with self._lock:
            self._halted = False

    @property
    def halted(self):
        return self._halted

    @property
    def moving(self):
        return self._moving

    def _watch(self):
        while not self._closed.wait(0.05):
            with self._lock:
                late = time.monotonic() - self._last_command > self._watchdog
                if not (self._moving and late) or self._closed.is_set():
                    continue
                try:
                    self.set_motor_model(0, 0, 0, 0)
                    print("[SAFETY] No new command - wheels stopped")
                except OSError as e:
                    print(f"[SAFETY] Could not reach the motor board: {e}")

    def close(self):
        with self._lock:
            self._closed.set()
            # Try more than once: a failed message would leave the wheels on
            for attempt in range(5):
                try:
                    super().close()
                    return
                except OSError as e:
                    print(f"[SAFETY] Stop failed, trying again: {e}")
                    time.sleep(0.05)
