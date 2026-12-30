"""
Mecanum Speed Calibration Tool
Fine-tune individual wheel speeds for perfect strafing
"""

import sys
import time
sys.path.append('/home/vince/Freenove_4WD_Smart_Car_Kit_for_Raspberry_Pi/Code/Server')
import robot_motors

# WHEEL SPEED MULTIPLIERS - Adjust these for perfect strafing
# Start with all at 1.0, then adjust based on which way it drifts
WHEEL_1_MULT = 1.0   # Front-Left (or left_upper_wheel)
WHEEL_2_MULT = 1.0   # Rear-Left (or left_lower_wheel)
WHEEL_3_MULT = 1.0   # Front-Right (or right_upper_wheel)
WHEEL_4_MULT = 1.0   # Rear-Right (or right_lower_wheel)

BASE_SPEED = 800

class MecanumCalibrator:
    def __init__(self):
        self.car = robot_motors.Car()
        self.multipliers = [WHEEL_1_MULT, WHEEL_2_MULT, WHEEL_3_MULT, WHEEL_4_MULT]
        
        print("="*70)
        print("MECANUM SPEED CALIBRATION TOOL")
        print("="*70)
        print(f"Current multipliers: {self.multipliers}")
        print("\nCalibration Guide for STRAFING:")
        print("-"*70)
        print("When strafing RIGHT and robot drifts:")
        print("  - Forward drift: DECREASE front wheels (1,3) or INCREASE rear (2,4)")
        print("  - Backward drift: INCREASE front wheels (1,3) or DECREASE rear (2,4)")
        print("  - Rotates CW: INCREASE left side (1,2) or DECREASE right (3,4)")
        print("  - Rotates CCW: DECREASE left side (1,2) or INCREASE right (3,4)")
        print("\nWhen strafing LEFT and robot drifts:")
        print("  - Forward drift: INCREASE front wheels (1,3) or DECREASE rear (2,4)")
        print("  - Backward drift: DECREASE front wheels (1,3) or INCREASE rear (2,4)")
        print("  - Rotates CW: INCREASE left side (1,2) or DECREASE right (3,4)")
        print("  - Rotates CCW: DECREASE left side (1,2) or INCREASE right (3,4)")
        print("\nAdjust in SMALL steps: 0.02-0.05 at a time")
        print("="*70)
    
    def strafe_right(self, duration=3):
        """Strafe right with current multipliers"""
        # Strafe right pattern: FL+, RL-, FR-, RR+
        speeds = [
            int(BASE_SPEED * self.multipliers[0]),   # Front-Left forward
            int(-BASE_SPEED * self.multipliers[1]),  # Rear-Left backward
            int(-BASE_SPEED * self.multipliers[2]),  # Front-Right backward
            int(BASE_SPEED * self.multipliers[3])    # Rear-Right forward
        ]
        
        print(f"\nStrafing RIGHT with speeds: {speeds}")
        print("Watch carefully: Does it move PURE sideways or drift?")
        
        self.car.set_motor_model(speeds[0], speeds[1], speeds[2], speeds[3])
        time.sleep(duration)
        self.car.set_motor_model(0, 0, 0, 0)
    
    def strafe_left(self, duration=3):
        """Strafe left with current multipliers"""
        # Strafe left pattern: FL-, RL+, FR+, RR-
        speeds = [
            int(-BASE_SPEED * self.multipliers[0]),  # Front-Left backward
            int(BASE_SPEED * self.multipliers[1]),   # Rear-Left forward
            int(BASE_SPEED * self.multipliers[2]),   # Front-Right forward
            int(-BASE_SPEED * self.multipliers[3])   # Rear-Right backward
        ]
        
        print(f"\nStrafing LEFT with speeds: {speeds}")
        print("Watch carefully: Does it move PURE sideways or drift?")
        
        self.car.set_motor_model(speeds[0], speeds[1], speeds[2], speeds[3])
        time.sleep(duration)
        self.car.set_motor_model(0, 0, 0, 0)
    
    def forward(self, duration=2):
        """Move forward - baseline test"""
        speeds = [int(BASE_SPEED * m) for m in self.multipliers]
        print(f"\nMoving FORWARD with speeds: {speeds}")
        self.car.set_motor_model(speeds[0], speeds[1], speeds[2], speeds[3])
        time.sleep(duration)
        self.car.set_motor_model(0, 0, 0, 0)
    
    def rotate_cw(self, duration=2):
        """Rotate clockwise"""
        speeds = [
            int(BASE_SPEED * self.multipliers[0]),
            int(BASE_SPEED * self.multipliers[1]),
            int(-BASE_SPEED * self.multipliers[2]),
            int(-BASE_SPEED * self.multipliers[3])
        ]
        print(f"\nRotating CLOCKWISE with speeds: {speeds}")
        self.car.set_motor_model(speeds[0], speeds[1], speeds[2], speeds[3])
        time.sleep(duration)
        self.car.set_motor_model(0, 0, 0, 0)
    
    def interactive_calibration(self):
        """Interactive calibration session"""
        print("\n" + "="*70)
        print("INTERACTIVE CALIBRATION MODE")
        print("="*70)
        
        while True:
            print("\n" + "-"*70)
            print("Current multipliers:")
            print(f"  Wheel 1 (FL): {self.multipliers[0]:.3f}")
            print(f"  Wheel 2 (RL): {self.multipliers[1]:.3f}")
            print(f"  Wheel 3 (FR): {self.multipliers[2]:.3f}")
            print(f"  Wheel 4 (RR): {self.multipliers[3]:.3f}")
            print("-"*70)
            print("\nCommands:")
            print("  r = Strafe RIGHT (3 sec)")
            print("  l = Strafe LEFT (3 sec)")
            print("  f = Forward (2 sec)")
            print("  t = Rotate CW (2 sec)")
            print("  1/2/3/4 = Adjust wheel multiplier")
            print("  s = Save and show final values")
            print("  q = Quit")
            
            cmd = input("\nEnter command: ").strip().lower()
            
            if cmd == 'r':
                self.strafe_right()
            elif cmd == 'l':
                self.strafe_left()
            elif cmd == 'f':
                self.forward()
            elif cmd == 't':
                self.rotate_cw()
            elif cmd in ['1', '2', '3', '4']:
                wheel_idx = int(cmd) - 1
                print(f"\nAdjusting Wheel {cmd} (current: {self.multipliers[wheel_idx]:.3f})")
                print("Enter new value (e.g., 1.05, 0.95) or +/- for increment:")
                
                adjust = input("Value: ").strip()
                
                if adjust.startswith('+'):
                    increment = float(adjust[1:]) if len(adjust) > 1 else 0.05
                    self.multipliers[wheel_idx] += increment
                elif adjust.startswith('-'):
                    decrement = float(adjust[1:]) if len(adjust) > 1 else 0.05
                    self.multipliers[wheel_idx] -= decrement
                else:
                    try:
                        self.multipliers[wheel_idx] = float(adjust)
                    except ValueError:
                        print("Invalid value!")
                        continue
                
                print(f"Wheel {cmd} now: {self.multipliers[wheel_idx]:.3f}")
            
            elif cmd == 's':
                print("\n" + "="*70)
                print("FINAL CALIBRATED VALUES:")
                print("="*70)
                print("Copy these into your code:")
                print(f"WHEEL_1_MULT = {self.multipliers[0]:.3f}  # Front-Left")
                print(f"WHEEL_2_MULT = {self.multipliers[1]:.3f}  # Rear-Left")
                print(f"WHEEL_3_MULT = {self.multipliers[2]:.3f}  # Front-Right")
                print(f"WHEEL_4_MULT = {self.multipliers[3]:.3f}  # Rear-Right")
                print("="*70)
            
            elif cmd == 'q':
                break
            
            else:
                print("Unknown command!")
            
            time.sleep(0.5)
    
    def cleanup(self):
        self.car.set_motor_model(0, 0, 0, 0)
        self.car.close()


if __name__ == "__main__":
    cal = MecanumCalibrator()
    
    try:
        cal.interactive_calibration()
    except KeyboardInterrupt:
        print("\n\nInterrupted!")
    finally:
        cal.cleanup()
        print("\nCalibration session ended.")
