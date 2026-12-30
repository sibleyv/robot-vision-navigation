"""
Motor direction setting shared by the robot and the calibration tool.

Some Freenove cars drive backward when told to go forward. Freenove's manual
fixes this by editing their motor.py, but that edit is lost whenever the kit
code is downloaded again, so the setting lives here instead.
"""

import sys
sys.path.append('/home/vince/Freenove_4WD_Smart_Car_Kit_for_Raspberry_Pi/Code/Server')
import motor

# -1 = motors are reversed on this car, 1 = motors match Freenove's default.
# Use 1 if Freenove's own motor.py has been edited to flip the direction.
MOTOR_DIRECTION = -1


class Car(motor.Ordinary_Car):
    def set_motor_model(self, duty1, duty2, duty3, duty4):
        super().set_motor_model(*(MOTOR_DIRECTION * d for d in (duty1, duty2, duty3, duty4)))
