"""
Find the lowest power that turns each wheel.

Keep the wheels off the ground. Each wheel's power rises slowly. Press Enter
as soon as that wheel starts turning steadily.
"""

import select
import signal
import sys
import time
import robot_motors

WHEELS = ['front-left', 'rear-left', 'front-right', 'rear-right']
START, STOP, STEP = 300, 1500, 50
STEP_TIME = 0.6  # seconds at each power level


def enter_pressed(timeout):
    if select.select([sys.stdin], [], [], timeout)[0]:
        sys.stdin.readline()
        return True
    return False


def find_start_power(car, wheel):
    for power in range(START, STOP + 1, STEP):
        duties = [0, 0, 0, 0]
        duties[wheel] = power
        car.set_motor_model(*duties)
        print(f"  power {power}", end='\r', flush=True)
        if enter_pressed(STEP_TIME):
            return power
    return None


def main():
    def stop(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGHUP, stop)

    car = robot_motors.Car(watchdog=2.0)
    results = {}
    try:
        for i, name in enumerate(WHEELS):
            input(f"\n{name}: press Enter to begin, then Enter again when it turns ")
            results[name] = find_start_power(car, i)
            car.set_motor_model(0, 0, 0, 0)
            time.sleep(0.5)
    except (KeyboardInterrupt, EOFError):
        print("\nStopped early")
    finally:
        car.close()

    print("\nPower needed to start turning:")
    for name, power in results.items():
        print(f"  {name:12} {power if power else f'did not turn by {STOP}'}")


if __name__ == '__main__':
    main()
