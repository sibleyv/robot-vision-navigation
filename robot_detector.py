"""
Raspberry Pi Robot - Object Detection & Avoidance System
Combines MobileNet SSD object detection with ultrasound distance sensing
"""

import cv2
import numpy as np
from picamera2 import Picamera2
from libcamera import controls
import signal
import math
import random
import time

# Add Freenove code to path and import their modules
import sys
sys.path.append('/home/vince/Freenove_4WD_Smart_Car_Kit_for_Raspberry_Pi/Code/Server')

# Import Freenove motor/servo modules
import robot_motors
import servo
from distance_sensor import RobotDistanceSensor
from floor_check import FloorCheck
from drive_log import DriveLog, feet
from head_sweep import HeadSweep, SIDE_TIME, SIDE_LIMIT

# Distance thresholds (in cm)
SAFE_DISTANCE = 30      # Stop
VEER_DISTANCE = 100     # Ignore obstacles farther away than this
STRAFE_CLEARANCE = 20   # Stop strafing if something is this close
FOLLOW_DISTANCE = 45    # Stay this far from a person
FOLLOW_RESUME = 55      # After stopping, wait for this much room to move again

# Camera head tilt. Below about 90 the distance sensor picks up the floor
# (it read 60cm no matter what was ahead); much higher misses low obstacles.
HEAD_TILT = 90

# Following a person
PERSON_CONFIDENCE = 0.4
PICTURE_SIZE = (640, 480)
PERSON_WIDTH_CM = 23000  # Distance in cm = this / width in the picture (measured
                         # at 2, 3 and 5 feet; the sensor can miss loose clothing)
STILL_TIME = 12.0       # A "person" who hasn't moved at all for this long is furniture
STILL_CHANGE = 0.015    # A person moves enough to change this much of their picture
                        # (measured: 0.022 for a person, under 0.001 for things)
IGNORE_TIME = 15.0      # Then don't follow anyone for this long, to get away from it
PERSON_FARTHEST = 290    # Anyone who looks smaller than this is probably a poster (cm)
FACE_DISTANCE = 90       # Closer than this, turn to face them before driving
PERSON_FLOOR_LINE = 0.56 # People reach below this part of the picture; posters don't
FOLLOW_MIN_SPEED = 500
FOLLOW_MAX_SPEED = 1000
FOLLOW_STEER = 500      # How hard to steer while driving
FOLLOW_LOST_TIME = 0.5  # Keep going this long if detection drops out

# Sidestepping things on the floor, recognized or not (see floor_check.py)
FLOOR_DISTANCE = 60     # Sidestep things closer than this (cm)
FLOOR_HALF_WIDTH = 16   # Half the robot's width plus some room (cm)
FLOOR_MAX_WIDTH = 45    # Wider things are left to TURN and STOP (cm)
NEAR_PERSON = 90        # This close to a person, things on the floor are their feet (cm)
PERSON_BEHIND = 45      # Something this much closer than the person isn't them (cm)
NEAR_PERSON_TIME = 10.0 # Remember this long how far away the person was
# How low a person reaches in the picture tells how near they are (0 = top,
# 1 = bottom), even if only one leg is visible. Measured at 2, 3 and 5 feet:
# reach = REACH_HORIZON + REACH_CM / distance in cm
REACH_HORIZON = 0.54
REACH_CM = 8.6
REACH_NEAR = 0.70       # Lower than this: right in front of the robot
REACH_FAR = 0.66        # Higher than this: not near, so anything close isn't them
STILL_THERE = 15        # If the camera loses someone near, but the distance stays within
                        # this, they're still there (cm)
STILL_THERE_GAP = 1.0   # The sensor can miss legs for this long (seconds)
STILL_THERE_TIME = 20.0 # Search anyway after this long without seeing them
FAR_TIME = 2.0          # Someone near has to look far away this long to count as far
LIGHT_ROOM = 15         # Light on the floor isn't an object if the distance sensor sees
                        # at least this far past it (cm)
EDGE_DISTANCE = 33      # Things this close touch the bottom of the picture (cm)
SIGHTING_TIME = 0.8     # Judge a person's distance from this long (seconds)
FRESH_TIME = 0.3        # Only go around things if the person was seen this recently
ROLL_RATE = 35          # About how fast it drives slowly (cm per second)
# When someone disappears, for example around a corner, drive to where they were
# last seen before searching
CHASE_WAIT = 1.0        # First give the camera this long to find them again (seconds)
CHASE_NEAREST = 90      # If they were closer than this, just search (cm)
CHASE_EXTRA = 20        # Go this much past the spot, to see around the corner (cm)
CHASE_STOP = 50         # Search early if something ahead is closer than this (cm)
CHASE_SPEED = 700
CHASE_RATE = 45         # About how fast that is on the real floor (cm per second)
# Following someone around a corner, it often ends up facing the edge of the wall.
# Then it looks for the opening beside it.
OPENING_ANGLES = (22, 45, 65)
OPENING_ROOM = 90       # An opening has at least this much room (cm)
MAX_OPENINGS = 2        # Look for one this often before searching on the spot
PERSON_FEET = 30        # Things this close to a person's distance are their feet (cm)
CHECK_TIME = 0.5        # If only the distance sensor sees something, stop this long and
                        # check again. Standing still it's reliable; driving, less so
SIDESTEP_SPEED = 1200
SIDESTEP_STEP = 0.3     # Shortest and longest sidestep (seconds)
SIDESTEP_LONGEST = 0.8
SIDESTEP_RATE = 25      # About how far it slides per second (cm)
SIDE_ANGLE = 70         # Look this far to the side first. At 45, the sensor's sound
                        # bounces away off a wall beside it, so the wall looks open
SIDE_ROOM = 35          # Only sidestep with this much room on that side (cm)
MAX_SIDESTEPS = 4
PASS_TIME = 1.5         # Then drive straight this long to get past it

# Driving speeds. Off the ground, wheel_test.py measured 450-700 to start the
# wheels turning. The floor needs more, so no wheel gets less than the minimum.
MIN_WHEEL_SPEED = 850   # For turning and sidestepping, which start from a stop
# Once rolling, the wheels need much less: 450 rolled smoothly on the floor and
# 350 stalled. So give them a short push, then settle to a slower steady speed.
PUSH_SPEED = 1000
PUSH_TIME = 0.2
MIN_ROLL_SPEED = 450
SPEED_CHANGE = 2000     # Most the speed may change per second
CRUISE_SPEED = 1000
BACKUP_SPEED = 1000
BACKUP_TIME = 0.5       # Short, since nothing can see behind the robot (seconds)
VEER_SPEED = 950        # Outer wheels
VEER_INNER_SPEED = 500  # Inner wheels
TURN_SPEED = 1500       # Turning on the spot
MANUAL_SLOW = 900       # Driving from the dashboard
MANUAL_FAST = 1300
SLOW_DISTANCE = 120     # Closer than this (cm), drive slowly
SLOW_SPEED = 550
PASS_SPEED = 600        # Driving past something it sidestepped

# Looking left and right while exploring (see head_sweep.py)
SWEEP_DISTANCE = 80     # Only look to the sides with this much room ahead (cm)
SWEEP_FLOOR_WIDTH = 25  # Keep watching things on the floor this close to its path (cm)
EXPLORE_SPEED = 700     # Slower than CRUISE_SPEED, since it looks away at times
SIDE_CLEAR = 45         # Steer away from things closer than this to a side (cm)
SIDE_TURN = 25          # Stop and turn away from things closer than this (cm)
SIDE_VEER_SPEED = 750   # Outer wheels when steering away
MAX_SIDE_TURNS = 4      # Turning away this often in a row means stuck
SIDE_TURNS_TIME = 3.0   # Driving this long without turning away starts a new count

# Finding open space: stop, look around with the distance sensor, and turn there
SURVEY_DISTANCE = 65    # Do this when something ahead is closer than this (cm)
STEER_DISTANCE = 160    # Before that, curve toward the side with more room (cm)
STEER_ROOM = 40         # If it has at least this much more (cm)
SURVEY_ANGLES = (-45, -22, 0, 22, 45)
SURVEY_OPEN = 70        # If no direction has this much room, turn around (cm)
TURN_PULSE = 0.12       # Turn in short steps and check after each one (seconds)
PULSE_ANGLE = 23        # About how far that turns, if the camera can't tell (degrees)
PULSE_LIMITS = (10, 45) # Don't believe the camera outside of these
FULL_CIRCLE = 18        # Most steps in a full circle
TURN_AROUND = 150       # Degrees
PROGRESS_TIME = 2.0     # Driving less than this between surveys means going nowhere
FLOOR_TURNS = 4         # Small turns away from something on the floor before a survey
ONE_TIME = ('TURN', 'SIDESTEP', 'SURVEY', 'REORIENT', 'NAVIGATE_AROUND', 'OPENING')
WALL_THINGS = ('tv', 'refrigerator', 'bed', 'oven', 'couch')  # Posters and walls often
                        # look like these; the distance sensor handles them better

# Timing (in seconds)
MOTOR_WATCHDOG = 0.7    # Stop the wheels if the program hangs this long
SMALL_WAIT = 0.4        # Wait before going around a small object
LARGE_WAIT = 1.0        # Wait before turning away from a large object
PERSON_WAIT = 3.0       # Wait for a person to move before turning away
STUCK_TIME = 2.6        # Driving without the view or the distance changing
STUCK_DISTANCE = 3      # Distance changes smaller than this (cm) don't count
TURN_STEP = 0.2         # Turn this long, then stop and look
FACE_STEP = 0.12        # Smaller step, to face a person or miss something on the floor
SMALL_TURNS = ('person', 'object on the floor')
LOOK_TIME = 0.4         # Time to look after each step (moving blurs the picture)
MAYBE_PERSON_TIME = 1.5 # Longest wait to confirm a possible person
SEARCH_TIME = 8.0       # Look around this long for a person who disappeared (about
                        # one full circle), then drive around to find them
PERSON_LOST_TIME = 2.0  # Hold still this long if a nearby person drops out
MEMORY_TIME = 2.0       # How long to remember an object that left the view
MOTION_INTERVAL = 0.13  # Time between frames compared for motion

def holding_text(action, speed):
    return " (holding distance)" if action == "FOLLOW" and not speed else ""


class ObjectDetector:
    def __init__(self, model_path='ssd_mobilenet_v3.tflite', 
                 labels_path='coco_labels.txt'):
        """Initialize the object detection model"""
        try:
            import ai_edge_litert.interpreter as tflite
        except ImportError:
            try:
                import tflite_runtime.interpreter as tflite
            except ImportError:
                import tensorflow.lite as tflite
        
        # Load TFLite model
        self.interpreter = tflite.Interpreter(model_path=model_path, num_threads=4)
        self.interpreter.allocate_tensors()
        
        # Get input and output details
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        self.input_shape = self.input_details[0]['shape'][1:3]
        
        # Load labels
        with open(labels_path, 'r') as f:
            self.labels = [line.strip() for line in f.readlines()]
    
    def detect(self, frame, confidence_threshold=0.5):
        """Run object detection on a frame with adaptive confidence"""
        # Preprocess image
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, self.input_shape)
        input_data = np.expand_dims(img_resized, axis=0)
        
        # Run inference
        self.interpreter.set_tensor(self.input_details[0]['index'], input_data)
        self.interpreter.invoke()
        
        # Get results
        boxes = self.interpreter.get_tensor(self.output_details[0]['index'])[0]
        classes = self.interpreter.get_tensor(self.output_details[1]['index'])[0]
        scores = self.interpreter.get_tensor(self.output_details[2]['index'])[0]
        
        # Small objects that are hard to detect - use lower confidence threshold
        small_objects = ['bottle', 'cup', 'bowl', 'vase', 'sports ball', 
                        'frisbee', 'fire hydrant']
        
        # Filter by confidence
        detections = []
        height, width = frame.shape[:2]
        
        for i in range(len(scores)):
            # Get class label first to determine threshold
            class_id = int(classes[i])
            if class_id < len(self.labels):
                class_label = self.labels[class_id]
            else:
                if class_id - 1 < len(self.labels) and class_id - 1 >= 0:
                    class_label = self.labels[class_id - 1]
                else:
                    class_label = f"unknown_{class_id}"
            
            # Adaptive confidence threshold
            is_small = any(small_obj in class_label.lower() for small_obj in small_objects)
            threshold = 0.35 if is_small else confidence_threshold
            if class_label == 'person':
                threshold = PERSON_CONFIDENCE
            
            if scores[i] > threshold:
                # Convert normalized coordinates to pixel coordinates
                ymin, xmin, ymax, xmax = boxes[i]
                bbox = [
                    int(xmin * width),
                    int(ymin * height),
                    int(xmax * width),
                    int(ymax * height)
                ]
                
                detections.append({
                    'class': class_label,
                    'confidence': float(scores[i]),
                    'bbox': bbox
                })
        
        return detections

class RobotController:
    ignore_people_until = 0
    spotted = None        # Where it saw a person while looking around
    surveyed = False      # Has it looked for open space yet?
    drive_seconds = 0     # Time spent driving since then
    last_think = 0
    log = None            # DriveLog, or None to not save anything
    follow_people = True  # False in Explore mode: go around people instead
    
    def __init__(self):
        """Initialize robot with detector and sensor"""
        self.detector = ObjectDetector()
        self.sensor = RobotDistanceSensor()
        if not self.sensor.wait_until_ready():
            raise SystemExit("No reading from the distance sensor. Check that the "
                             "Load Switch (S2) is on, then check the sensor's wiring.")
        
        # Initialize motor controller
        self.car = robot_motors.Car(watchdog=MOTOR_WATCHDOG)
        
        # Motor calibration for FORWARD movement
        # Adjust these if pulling left/right when going forward
        self.forward_mults = [1.13, 1.08, 0.97, 0.87]  # [FL, RL, FR, RR]
        
        # Motor calibration for STRAFING (from your calibration)
        self.strafe_mults = [1.05, 0.5, 1.05, 1.0]  # [FL, RL, FR, RR]
        
        # Initialize servo for camera pan
        self.servo = servo.Servo()
        self.servo_center = 90  # Center position
        self.servo_left = 45    # Look left
        self.servo_right = 135  # Look right
        self.servo_angle = self.servo_center
        
        self.head = HeadSweep(self.point_head, self.servo_center)
        self.floor = FloorCheck()
        self.reset_state()
        
        # Initialize camera
        self.camera = Picamera2()
        config = self.camera.create_preview_configuration(
            main={"size": PICTURE_SIZE, "format": "RGB888"}
        )
        self.camera.configure(config)
        # Short exposures keep the picture sharp while moving
        self.camera.set_controls({"AeExposureMode": controls.AeExposureModeEnum.Short})
        self.camera.start()
        time.sleep(2)
        
        # Set servo to center position
        self.servo.set_servo_pwm('0', self.servo_center)
        self.servo.set_servo_pwm('1', HEAD_TILT)
        time.sleep(0.5)
    
    def reset_state(self):
        """Forget timers and remembered objects, e.g. after a maneuver"""
        self.stopped_since = None
        self.stuck_since = None
        self.driving = False
        self.driving_alone = False
        self.distance_anchor = None   # Distance when it last changed
        self.distance_anchor_time = 0
        self.turn_steps = 0           # 0 = not turning away from anything
        self.look_until = 0
        self.maybe_person_since = None
        
        # Multi-frame tracking for object persistence
        self.detection_history = []
        self.history_length = 5
        
        # Motion detection for stuck detection
        self.previous_frame = None
        self.previous_frame_time = 0
        self.was_moving = True
        self.motion_threshold = 300
        
        # Last nearby object, and last person followed
        self.last_detected_object = None
        self.last_detected_time = 0
        self.floor_history = []       # Sidestepping something on the floor
        self.sidesteps = 0
        self.check_until = None       # Stopped to check what the distance sensor saw
        self.sidestep_direction = None
        self.sidestep_time = SIDESTEP_STEP
        self.floor_turns = 0
        self.floor_turn_time = 0
        self.floor_turn_direction = None
        self.pass_until = 0
        self.wheel_speeds = None      # Current [left, right] while driving
        self.push_until = 0
        self.drive_time = 0
        self.follow_offset = 0
        self.follow_gap = 0
        self.width_gaps = []
        self.sightings = []           # Recent (time, distance by width, reach) of the person
        self.holding = False
        self.follow_time = None
        self.chase_left = None        # How far it still is to where they were last seen
        self.chased = False           # Already went there
        self.chase_time = 0
        self.chase_from = None        # Distance ahead at that time
        self.openings = 0             # Looked for a way around the corner this often
        self.person_seen = None       # Last time the person was really in view
        self.person_gap = 0
        self.person_bottoms = []
        self.person_box = None
        self.near_distance = None     # Distance sensor reading when they were near
        self.still_there_time = 0
        self.near_time = 0
        self.floor_ahead_time = 0
        self.still_picture = None     # To notice "people" who never move
        self.still_since = 0
        self.still_checked = 0
        self.near = False
        self.side_turns = 0           # Turning away from things beside it
        self.side_turn_time = 0
        self.last_decision = ("LOOK", 0, None, None)
        self.last_distance = None
        self.head.look_ahead(time.monotonic())
        self.head.forget()
    
    def note(self, text):
        """Print something worth knowing, and save it in the drive log"""
        print(text)
        if self.log:
            self.log.note(text)
    
    def point_head(self, angle):
        self.servo.set_servo_pwm('0', angle)
        self.servo_angle = angle
    
    def update_detection_history(self, detections):
        """Update the detection history buffer"""
        self.detection_history.append(detections)
        if len(self.detection_history) > self.history_length:
            self.detection_history.pop(0)
    
    def count_recent_detections(self, object_class):
        """Count how many recent frames contained this object class"""
        count = 0
        for frame_detections in self.detection_history:
            for detection in frame_detections:
                if object_class.lower() in detection['class'].lower():
                    count += 1
                    break
        return count
    
    def is_persistent_object(self, object_class):
        """Check if an object has been detected consistently across frames"""
        needed = min(3, len(self.detection_history))
        return self.count_recent_detections(object_class) >= needed

    def detect_motion(self, current_frame, now=None):
        """Detect if the robot is actually moving by comparing frames"""
        now = time.monotonic() if now is None else now
        
        # Frames too close together look alike even when moving
        if self.previous_frame is not None and now - self.previous_frame_time < MOTION_INTERVAL:
            return self.was_moving
        
        gray_current = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
        
        if self.previous_frame is not None:
            frame_diff = cv2.absdiff(self.previous_frame, gray_current)
            self.was_moving = bool(np.sum(frame_diff > 30) > self.motion_threshold)
        
        self.previous_frame = gray_current
        self.previous_frame_time = now
        return self.was_moving

    def find_person(self, detections, frame_height):
        """Return the largest (usually nearest) person standing on the floor"""
        def area(detection):
            x1, y1, x2, y2 = detection['bbox']
            return (x2 - x1) * (y2 - y1)
        
        people = [d for d in detections if d['class'] == 'person'
                  and d['bbox'][3] > frame_height * PERSON_FLOOR_LINE
                  and d['bbox'][2] - d['bbox'][0] > PERSON_WIDTH_CM / PERSON_FARTHEST]
        return max(people, key=area) if people else None

    def is_close(self, bbox, distance, frame_height, frame_width):
        """Estimate whether an object is near enough to matter"""
        x1, y1, x2, y2 = bbox
        near_bottom = y2 > frame_height * 0.85
        
        # Low objects can sit under the distance sensor's beam
        if near_bottom and y1 > frame_height * 0.5:
            return True
        
        # Straight ahead: the distance sensor can measure it
        if x1 < frame_width / 2 < x2:
            return distance < VEER_DISTANCE
        
        # Off to the side: nearer objects reach lower in the picture
        return near_bottom
    
    def find_obstacle(self, detections, distance, frame_height, frame_width, person=None):
        """Return the first nearby object in the robot's path"""
        for detection in detections:
            if detection is person:
                continue
            
            x1, y1, x2, y2 = detection['bbox']
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2
            
            # Skip things the person is wearing or carrying
            if person:
                px1, py1, px2, py2 = person['bbox']
                if px1 <= center_x <= px2 and py1 <= center_y <= py2:
                    continue
            
            in_path = (y2 > frame_height * 0.5 and
                       frame_width * 0.2 < center_x < frame_width * 0.8)
            
            if in_path and self.is_close(detection['bbox'], distance, frame_height, frame_width):
                return detection
        
        return None

    def is_large_object(self, obj_name):
        """Check if object is large (furniture/walls) vs small (navigable)"""
        if not obj_name:
            return False
        
        large_objects = ['couch', 'chair', 'dining table', 'bed', 'toilet', 
                       'desk', 'bench', 'refrigerator', 'oven', 'tv',
                       'person', 'dog', 'cat', 'bicycle', 'car', 'motorcycle',
                       'airplane', 'bus', 'train', 'truck', 'boat']
        
        return any(large_obj in obj_name.lower() for large_obj in large_objects)
    
    def floor_blocker(self, floor_objects, person_distance):
        """Return the nearest thing on the floor that the robot would drive into"""
        for thing in floor_objects:
            if thing['wide'] or thing['right'] - thing['left'] > FLOOR_MAX_WIDTH:
                continue
            if thing['distance'] > FLOOR_DISTANCE:
                continue
            if person_distance is not None and thing['distance'] > person_distance - PERSON_FEET:
                continue
            if thing['left'] < FLOOR_HALF_WIDTH and thing['right'] > -FLOOR_HALF_WIDTH:
                return thing
        return None
    
    def avoid_floor_object(self, floor_objects, distance, following, now):
        """Sidestep something on the floor, then drive past it.
        
        Returns a decision, or None if there is nothing to avoid.
        """
        person_distance = self.person_gap if following and self.width_gaps else None
        blocker = self.floor_blocker(floor_objects, person_distance)
        self.floor_history = (self.floor_history + [blocker is not None])[-4:]
        seen = sum(self.floor_history)
        
        if self.check_until is not None:
            if now < self.check_until:
                return "LOOK", 0, 'object on the floor', None
            self.check_until = None
            if seen < 3:
                self.note("→ Stopped to check: nothing there after all")
        elif (self.sidesteps == 0 and seen >= 3 and self.driving
              and blocker is not None and blocker.get('sensor_only')):
            self.check_until = now + CHECK_TIME
            return "LOOK", 0, 'object on the floor', None
        
        if self.sidesteps == 0 and seen < 3:
            if now < self.pass_until and distance >= SAFE_DISTANCE and not self.holding:
                return "PASS", PASS_SPEED, 'object on the floor', None
            return None
        
        # Hold still until the picture is steady and there are enough looks
        if now < self.look_until or len(self.floor_history) < 4 or 0 < seen < 3:
            return "LOOK", 0, 'object on the floor', None
        
        if seen == 0:
            self.sidesteps = 0
            self.pass_until = now + PASS_TIME
            return "PASS", PASS_SPEED, 'object on the floor', None
        
        if blocker is None:
            return "LOOK", 0, 'object on the floor', None
        
        if not following:
            # Exploring, so there's no need to get past it: go somewhere else
            self.floor_history = []
            if now - self.floor_turn_time > 4:
                self.floor_turns = 0
            self.floor_turns += 1
            self.floor_turn_time = now
            if self.floor_turns > FLOOR_TURNS:
                self.floor_turns = 0
                return "SURVEY", 0, 'object on the floor', None
            if self.floor_turns == 1:
                middle = (blocker['left'] + blocker['right']) / 2
                self.floor_turn_direction = 'right' if middle <= 0 else 'left'
            return "TURN", TURN_SPEED, 'object on the floor', self.floor_turn_direction
        
        if self.sidesteps >= MAX_SIDESTEPS:
            self.note("→ Could not sidestep it - REORIENT")
            return "REORIENT", 0, 'object on the floor', None
        
        if self.sidesteps == 0:
            # Go whichever way is shorter, and stick with it
            shift_left = FLOOR_HALF_WIDTH - blocker['left']
            shift_right = FLOOR_HALF_WIDTH + blocker['right']
            self.sidestep_direction = 'left' if shift_left < shift_right else 'right'
        needed = (FLOOR_HALF_WIDTH + blocker['right'] if self.sidestep_direction == 'right'
                  else FLOOR_HALF_WIDTH - blocker['left'])
        self.sidestep_time = max(SIDESTEP_STEP, min(SIDESTEP_LONGEST, needed / SIDESTEP_RATE))
        self.sidesteps += 1
        self.floor_history = []
        return "SIDESTEP", SIDESTEP_SPEED, 'object on the floor', self.sidestep_direction
    
    def still_there(self, distance, now):
        """Does the distance sensor still see the person who was near?"""
        if (self.near_distance is not None and distance < NEAR_PERSON
                and self.near_distance < NEAR_PERSON
                and distance - self.near_distance < STILL_THERE):
            self.still_there_time = now
        return now - self.still_there_time < STILL_THERE_GAP
    
    def real_floor_objects(self, floor_objects, distance, now):
        """Drop things at the very bottom of the picture that came from nowhere.
        
        A real object is seen farther away first, or by the distance sensor.
        Rugs and patterned floors show up there out of nothing.
        Also drop light shining on the floor, if the distance sensor sees past it.
        """
        floor_objects = [thing for thing in floor_objects if not (
            thing.get('light') and distance > thing['distance'] + LIGHT_ROOM)]
        if any(EDGE_DISTANCE <= thing['distance'] <= 75 and not thing['wide']
               and abs(thing['left'] + thing['right']) / 2 < 30 for thing in floor_objects):
            self.floor_ahead_time = now
        if now - self.floor_ahead_time < 3 or distance < FOLLOW_DISTANCE:
            return floor_objects
        return [thing for thing in floor_objects if thing['distance'] >= EDGE_DISTANCE]
    
    def judge_person(self):
        """Return how far away the person looks (cm), and whether they're near"""
        width_gap = float(np.median(self.width_gaps))
        reach = float(np.median(self.person_bottoms))
        reach_gap = REACH_CM / max(0.02, reach - REACH_HORIZON)
        if reach >= REACH_NEAR:
            return min(width_gap, max(40.0, reach_gap)), True
        if reach < REACH_FAR:
            return max(width_gap, reach_gap), False
        return width_gap, width_gap < NEAR_PERSON
    
    def follow_speed(self, distance):
        """Slow down on the way to FOLLOW_DISTANCE, then hold there"""
        if distance <= FOLLOW_DISTANCE:
            return 0
        closeness = min(1.0, (distance - FOLLOW_DISTANCE) / FOLLOW_DISTANCE)
        return int(FOLLOW_MIN_SPEED + closeness * (FOLLOW_MAX_SPEED - FOLLOW_MIN_SPEED))
    
    def decide_action(self, detections, distance, frame_shape, is_moving, now=None, floor_objects=()):
        """Decide the next action: (action, speed, object, position)
        
        For FOLLOW, position is how far the person is from the center of the
        picture, from -1 (left edge) to 1 (right edge).
        """
        now = time.monotonic() if now is None else now
        decision = self._decide(detections, distance, frame_shape, is_moving, now, floor_objects)
        action, speed = decision[:2]
        self.driving = action != "STOP" and speed != 0
        # Someone walking ahead at the same pace also gives a steady distance
        self.driving_alone = self.driving and action not in ("FOLLOW", "TURN", "SIDESTEP")
        if action in ("TURN", "SIDESTEP"):
            self.head.forget()
        if action == "TURN":
            step = FACE_STEP if decision[2] in SMALL_TURNS else TURN_STEP
            self.look_until = now + step + LOOK_TIME
            self.driving = False
        elif action == "SIDESTEP":
            self.look_until = now + SIDESTEP_STEP + LOOK_TIME
            self.driving = False
        return decision
    
    def distance_is_stuck(self, distance, now):
        """Driving, but the distance to what's ahead stays the same"""
        out_of_range = distance > 250
        if (not self.driving_alone or out_of_range or self.distance_anchor is None
                or abs(distance - self.distance_anchor) > STUCK_DISTANCE):
            self.distance_anchor = distance
            self.distance_anchor_time = now
            return False
        return now - self.distance_anchor_time > STUCK_TIME
    
    def away_from(self, obstacle, frame_width):
        """Pick the side with more room, given where the obstacle is"""
        if obstacle is None:
            return 'right'
        x1, _, x2, _ = obstacle['bbox']
        return 'right' if (x1 + x2) / 2 <= frame_width / 2 else 'left'
    
    def _decide(self, detections, distance, frame_shape, is_moving, now, floor_objects):
        frame_height, frame_width = frame_shape[:2]
        looking = now < self.look_until
        
        # CASE 1: NO DISTANCE READING - never drive without it
        if distance is None:
            self.stuck_since = None
            return "STOP", 0, "no distance reading", None
        
        floor_objects = self.real_floor_objects(floor_objects, distance, now)
        person = self.find_person(detections, frame_height)
        # Drop posters and other "people" who aren't on the floor
        detections = [d for d in detections if d['class'] != 'person'] + ([person] if person else [])
        if not self.follow_people or now < self.ignore_people_until:
            person = None  # Still in detections, so it counts as an obstacle
        self.update_detection_history(detections)
        obstacle = self.find_obstacle(detections, distance, frame_height, frame_width, person)
        
        nearby = obstacle or (person if distance < VEER_DISTANCE else None)
        if nearby:
            self.last_detected_object = nearby['class']
            self.last_detected_time = now
        elif now - self.last_detected_time > MEMORY_TIME:
            self.last_detected_object = None
        
        if self.chase_left is not None:
            if self.driving:
                passed = min(0.3, now - self.chase_time)
                rate = ROLL_RATE if distance < SLOW_DISTANCE else CHASE_RATE
                # The distance to what's ahead shows how far it really drove, unless
                # it jumps because the sensor now sees something else
                closer = (self.chase_from or 0) - distance
                if not 0.5 * rate * passed < closer < 2 * rate * passed:
                    closer = rate * passed
                self.chase_left -= closer
            self.chase_from = distance
            self.chase_time = now
        
        # CASE 2: STUCK (driving, but the distance or the view isn't changing)
        if self.distance_is_stuck(distance, now):
            self.note(f"→ Distance stuck at {distance:.1f}cm - REORIENT")
            return "REORIENT", 0, None, None
        
        if self.driving and not is_moving:
            if self.stuck_since is None:
                self.stuck_since = now
            elif now - self.stuck_since > STUCK_TIME:
                self.note("→ Motion stuck - REORIENT")
                return "REORIENT", 0, None, None
        else:
            self.stuck_since = None
        
        # CASE 3: SOMETHING ON THE FLOOR IN THE WAY - sidestep it
        following = self.follow_time is not None
        just_followed = following and now - self.follow_time < PERSON_LOST_TIME
        confirmed = person is not None and (just_followed or self.is_persistent_object('person'))
        if confirmed:
            # These jump around between frames, so use the middle of the last few,
            # but only recent ones: it may be driving toward them
            x1, _, x2, _ = self.person_box = person['bbox']
            self.sightings = [sight for sight in self.sightings
                              if now - sight[0] < SIGHTING_TIME][-6:]
            self.sightings.append((now, PERSON_WIDTH_CM / max(1, x2 - x1),
                                   person['bbox'][3] / frame_height))
            self.width_gaps = [sight[1] for sight in self.sightings]
            self.person_bottoms = [sight[2] for sight in self.sightings]
            self.person_seen = now
            self.chase_left = None
            self.chased = False
            self.openings = 0
            self.person_gap, near = self.judge_person()
            if near:
                self.near_time = now
                self.near_distance = distance
            elif self.near and self.still_there(distance, now) and now - self.near_time < FAR_TIME:
                # One odd look at someone it's right in front of doesn't count
                near = True
                self.person_gap = min(self.person_gap, distance)
            self.near = near
        since_seen = float('inf') if self.person_seen is None else now - self.person_seen
        near_person = (following or confirmed) and since_seen < NEAR_PERSON_TIME and self.near
        if following and now < self.pass_until:
            # Stop passing once it has probably reached the person
            if min(distance, self.person_gap - ROLL_RATE * min(since_seen, 10)) < FOLLOW_RESUME:
                self.pass_until = 0
        if now < self.pass_until:
            near_person = False
        
        avoid = None
        if near_person:
            # Those are their feet: stop in front of them, don't go around
            self.sidesteps = 0
            self.floor_history = []
            self.pass_until = 0
        elif (self.sidesteps or now < self.pass_until or self.chase_left is not None or
              not ((person and not confirmed) or (following and since_seen > FRESH_TIME))):
            # (While it stands still looking for someone, there's nothing to avoid)
            things = list(floor_objects)
            if (following and self.chase_left is None
                    and since_seen < NEAR_PERSON_TIME and distance < FLOOR_DISTANCE
                    and self.person_gap > distance + PERSON_BEHIND
                    and not any(abs(thing['distance'] - distance) < 20 for thing in things)):
                # The distance sensor sees something in front of the person that
                # the floor check missed
                things.append({'distance': distance, 'left': -10, 'right': 10, 'wide': False,
                               'sensor_only': True})
            avoid = self.avoid_floor_object(things, distance, following, now)
        if avoid:
            if following:
                # Don't give up on the person while going around
                self.follow_time = now
            self.stopped_since = None
            return avoid
        
        # The distance sensor may be seeing something low beside the path
        beside = not near_person and any(abs(thing['distance'] - distance) < 20 and
                     (person is None or not self.width_gaps or
                      thing['distance'] < np.median(self.width_gaps) - PERSON_FEET)
                     for thing in floor_objects if not thing['wide'])
        
        # CASE 4: FOLLOW A PERSON
        if confirmed:
            x1, _, x2, _ = person['bbox']
            offset = max(-1.0, min(1.0, (x1 + x2) / frame_width - 1))
            self.follow_offset = offset
            self.follow_time = now
            self.stopped_since = None
            self.maybe_person_since = None
            self.turn_steps = 0
            gap = self.person_gap
            if not beside or distance < SAFE_DISTANCE:
                gap = min(gap, distance)
            feet = self.floor_blocker(floor_objects, None) if near_person else None
            if feet:
                gap = min(gap, feet['distance'])
            self.holding = gap <= (FOLLOW_RESUME if self.holding else FOLLOW_DISTANCE)
            speed = 0 if self.holding else self.follow_speed(gap)
            self.follow_gap = gap
            
            if gap < FACE_DISTANCE and abs(offset) > (0.35 if self.holding else 0.5):
                # Nearby but off to the side: turn a little, never drive past them
                if looking:
                    return "LOOK", 0, 'person', None
                return "TURN", TURN_SPEED, 'person', 'right' if offset > 0 else 'left'
            return "FOLLOW", speed, 'person', offset
        
        # Might be a person: hold still for a moment to make sure
        if person:
            if self.maybe_person_since is None:
                self.maybe_person_since = now
            if now - self.maybe_person_since < MAYBE_PERSON_TIME:
                return "LOOK", 0, 'maybe a person', None
        elif self.count_recent_detections('person') == 0:
            self.maybe_person_since = None
        
        # Lost them: wait a moment, go to where they were, then look around
        if self.follow_time is not None:
            lost_for = now - self.follow_time
            if (self.chase_left is None and not self.chased and not self.near
                    and lost_for > CHASE_WAIT and self.person_gap > CHASE_NEAREST):
                self.chase_left = self.person_gap + CHASE_EXTRA - ROLL_RATE * FOLLOW_LOST_TIME
                self.chase_time = now
            if self.chase_left is not None:
                self.holding = False
                self.width_gaps = []
                # Start the search from here once it arrives
                self.follow_time = now - PERSON_LOST_TIME
                if self.chase_left > 0 and distance > CHASE_STOP:
                    speed = SLOW_SPEED if distance < SLOW_DISTANCE else CHASE_SPEED
                    return "CHASE", speed, 'where they were last seen', None
                if self.chase_left > CHASE_EXTRA and self.openings < MAX_OPENINGS:
                    self.openings += 1
                    return "OPENING", 0, 'a way around the corner', None
                self.chase_left = None
                self.chased = True
                self.look_until = now + LOOK_TIME
                return "LOOK", 0, 'lost the person', None
            if lost_for > PERSON_LOST_TIME:
                self.holding = False
                self.width_gaps = []
            speed = 0 if self.holding else self.follow_speed(min(distance, self.follow_gap))
            if speed and lost_for < FOLLOW_LOST_TIME:
                return "FOLLOW", speed, 'person', self.follow_offset
            if self.near and since_seen < STILL_THERE_TIME and self.still_there(distance, now):
                # Up close the camera only sees legs and often loses them, but
                # something is still right there. Search once it's gone.
                self.holding = True
                self.follow_time = now - FOLLOW_LOST_TIME
                return "LOOK", 0, 'lost the person', None
            if lost_for < PERSON_LOST_TIME or (looking and lost_for < SEARCH_TIME):
                return "LOOK", 0, 'lost the person', None
            if lost_for < SEARCH_TIME:
                # Search toward the side where they were last seen
                return "TURN", TURN_SPEED, 'lost the person', 'left' if self.follow_offset < 0 else 'right'
            self.note("→ Person not found - driving around to look for them")
            self.follow_time = None
        
        # CASE 5: STOPPED (something closer than SAFE_DISTANCE)
        if distance < SAFE_DISTANCE:
            if self.stopped_since is None:
                self.stopped_since = now
            waited = now - self.stopped_since
            stopped_object = self.last_detected_object
            
            if stopped_object and not self.is_large_object(stopped_object):
                if waited > SMALL_WAIT:
                    self.note(f"→ Small object '{stopped_object}' - NAVIGATE_AROUND")
                    return "NAVIGATE_AROUND", 0, stopped_object, None
            elif waited > (PERSON_WAIT if stopped_object == 'person' else LARGE_WAIT):
                self.note(f"→ {stopped_object or 'Unknown obstacle'} - REORIENT")
                return "REORIENT", 0, stopped_object, None
            
            return "STOP", 0, stopped_object, None
        
        self.stopped_since = None
        
        # CASE 6: SOMETHING AHEAD - look for the direction with the most room.
        # Trust the distance sensor here: the camera often loses nearby objects.
        # Small objects are left to NAVIGATE_AROUND.
        seen = self.last_detected_object
        small_ahead = seen is not None and not self.is_large_object(seen)
        if distance < SURVEY_DISTANCE and not small_ahead:
            if self.turn_steps == 0:
                # Look first: this could be a person
                self.turn_steps = 1
                self.look_until = max(self.look_until, now + LOOK_TIME)
                looking = True
            if looking:
                return "LOOK", 0, seen, None
            self.turn_steps = 0
            return "SURVEY", 0, seen, None
        self.turn_steps = 0
        if looking:
            return "LOOK", 0, None, None
        
        # CASE 7: OBSTACLE NEARBY - veer around it
        if (obstacle and obstacle['class'] not in WALL_THINGS
                and self.is_persistent_object(obstacle['class'])):
            return "VEER", VEER_SPEED, obstacle['class'], self.away_from(obstacle, frame_width)
        
        # CASE 8: PETS - back away
        for detection in detections:
            if detection['class'] in ('cat', 'dog'):
                return "AVOID", -BACKUP_SPEED, detection['class'], None
        
        # CASE 9: SOMETHING CLOSE ON ONE SIDE - steer away from it
        beside = self.avoid_side(distance, now)
        if beside:
            return beside
        
        # CASE 10: CLEAR PATH
        return "CONTINUE", EXPLORE_SPEED, None, None

    def avoid_side(self, distance, now):
        """Steer away from something beside the path, or toward more room"""
        left = self.head.distance('left', now)
        right = self.head.distance('right', now)
        left = 999 if left is None else left
        right = 999 if right is None else right
        away = 'right' if left < right else 'left'
        seen = f"something on the {'left' if away == 'right' else 'right'}"
        
        if min(left, right) < SIDE_TURN:
            if now - self.side_turn_time > SIDE_TURNS_TIME:
                self.side_turns = 0
            self.side_turns += 1
            self.side_turn_time = now
            if max(left, right) < SIDE_TURN or self.side_turns > MAX_SIDE_TURNS:
                self.note("→ Too tight on both sides - REORIENT")
                return "REORIENT", 0, None, None
            return "TURN", TURN_SPEED, seen, away
        
        # With things on both sides, like a doorway, drive straight through
        if min(left, right) < SIDE_CLEAR <= max(left, right):
            return "VEER", SIDE_VEER_SPEED, seen, away
        
        # Something is coming up ahead: curve toward the side with more room
        if (distance < STEER_DISTANCE and max(left, right) < 999 and min(left, right) >= SIDE_CLEAR
                and max(left, right) > distance + STEER_ROOM
                and abs(left - right) > STEER_ROOM):
            return "VEER", SIDE_VEER_SPEED, f"more room on the {away}", away
        return None
    
    def think(self, frame, detections, taken):
        """Decide what to do, whichever way the head is pointing.
        
        taken is when the picture was taken, since the head may have moved since.
        Returns (action, speed, object, position), distance, floor objects.
        """
        now = time.monotonic()
        head = self.head
        if self.last_decision[0] in ("CONTINUE", "VEER", "FOLLOW", "CHASE") and self.last_decision[1]:
            self.drive_seconds += min(0.3, now - self.last_think)
        self.last_think = now
        
        if head.side or not head.settled(taken):
            return self.glance(detections, frame.shape, now, taken), self.last_distance, []
        
        distance = self.sensor.get_distance(since=head.settled_at)
        if distance is None and self.sensor.get_distance() is not None:
            # The head just came back, and the next ping isn't in yet
            return self.last_decision, self.last_distance, []
        
        floor_objects = self.floor.find(frame)
        is_moving = self.detect_motion(frame)
        decision = self.decide_action(detections, distance, frame.shape, is_moving,
                                      floor_objects=floor_objects)
        if self.never_moves(frame, decision, now):
            self.note("→ That person hasn't moved at all, so it's probably furniture")
            if self.log:
                self.log.picture(frame, 'furniture')
            self.ignore_people_until = now + IGNORE_TIME
            decision = ("SURVEY", 0, 'not a person', None)
        # This is repeated while the head moves, so never keep a one-time move
        self.last_decision = (("LOOK", 0, decision[2], None) if decision[0] in ONE_TIME
                              else decision)
        self.last_distance = distance
        
        # Only look away when exploring, with nothing ahead that needs watching
        action, _, seen, _ = decision
        exploring = action == "CONTINUE" or (action == "VEER" and str(seen).startswith(("something", "more room")))
        watching = any(not thing['wide'] and thing['left'] < SWEEP_FLOOR_WIDTH
                       and thing['right'] > -SWEEP_FLOOR_WIDTH for thing in floor_objects)
        person = self.follow_people and self.count_recent_detections('person') > 0
        if exploring and not watching and not person:
            if not head.knows_both_sides():
                # Just started or turned: look both ways before setting off
                self.driving = self.driving_alone = False
                decision = self.last_decision = ("LOOK", 0, 'both ways', None)
                head.start_side(now)
            elif distance >= SWEEP_DISTANCE:
                head.start_side(now)
        return decision, distance, floor_objects
    
    def never_moves(self, frame, decision, now):
        """Has the person it's waiting by been completely still for a long time?"""
        action, speed, seen, _ = decision
        waiting = (seen in ('person', 'lost the person') and self.person_box
                   and (action == "LOOK" or action == "FOLLOW" and not speed))
        if not waiting:
            self.still_picture = None
            return False
        if self.still_picture is not None and now - self.still_checked < 0.4:
            return False
        
        self.still_checked = now
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (0, 0), 2).astype(np.float32)
        if self.still_picture is not None:
            x1, y1, x2, y2 = [max(0, int(v)) for v in self.person_box]
            change = (gray - self.still_picture)[y1:y2, x1:x2]
            if change.size and np.mean(np.abs(change - np.median(change)) > 8) < STILL_CHANGE:
                return now - self.still_since > STILL_TIME
        self.still_picture = gray
        self.still_since = now
        return False
    
    def glance(self, detections, frame_shape, now, taken):
        """Handle a picture taken while the head is turned or turning"""
        head = self.head
        self.previous_frame = None  # The head moved, so the view changed anyway
        latest = self.sensor.get_distance()
        
        # Whichever way it's pointing, this is too close (or not working)
        if latest is None or (head.side and latest < SIDE_TURN):
            if head.side and latest is not None:
                head.remember(latest, now)
            head.look_ahead(now)
            self.last_decision = ("STOP", 0, "no distance reading" if latest is None
                                  else "something close", None)
            self.driving = self.driving_alone = False
            return self.last_decision
        
        if head.side and head.settled(taken):
            waited = now - head.settled_at
            distance = self.sensor.get_distance(since=head.settled_at)
            if distance is not None:
                head.remember(distance, now)
            if (self.follow_people and now >= self.ignore_people_until
                    and self.find_person(detections, frame_shape[0])):
                head.people += 1
            if head.people >= 3:
                # Turn toward them, the same way it looks for someone it lost
                self.note(f"→ Person on the {head.side}")
                self.follow_offset = -1 if head.side == 'left' else 1
                self.follow_time = now - PERSON_LOST_TIME
                self.width_gaps = []
                self.last_decision = ("LOOK", 0, 'maybe a person', None)
                head.look_ahead(now)
            elif waited >= SIDE_LIMIT and distance is None:
                head.remember(None, now)
                head.look_ahead(now)
            elif distance is not None and waited >= SIDE_TIME:
                head.look_ahead(now)
        return self.last_decision
    
    def move_servo_gradually(self, target_angle, step_size=15, step_delay=0.08):
        """Move servo gradually from where it is to the target angle"""
        step = step_size if target_angle > self.servo_angle else -step_size
        
        for angle in range(self.servo_angle, target_angle, step):
            self.servo.set_servo_pwm('0', angle)
            time.sleep(step_delay)
        
        self.servo.set_servo_pwm('0', target_angle)
        self.servo_angle = target_angle
        time.sleep(step_delay)
    
    def set_wheels(self, fl, rl, fr, rr, least=MIN_WHEEL_SPEED):
        """Send wheel speeds, raising any that are too weak to turn a wheel"""
        def enough(speed):
            if speed == 0:
                return 0
            return int(max(least, abs(speed)) * (1 if speed > 0 else -1))
        
        self.car.set_motor_model(enough(fl), enough(rl), enough(fr), enough(rr))
    
    def drive(self, left, right):
        """Drive smoothly: a short push from a stop, then gradual speed changes"""
        now = time.monotonic()
        wanted = [left, right]
        forward = left + right > 0
        
        if (not self.car.moving or self.wheel_speeds is None
                or (sum(self.wheel_speeds) > 0) != forward):
            push = PUSH_SPEED if forward else -PUSH_SPEED
            self.wheel_speeds = [push, push]
            self.push_until = now + PUSH_TIME
        elif now >= self.push_until:
            most = SPEED_CHANGE * min(0.2, now - self.drive_time)
            self.wheel_speeds = [old + max(-most, min(most, new - old))
                                 for old, new in zip(self.wheel_speeds, wanted)]
        self.drive_time = now
        
        # Apply the minimum before the calibration, or it would cancel the
        # calibration at low speeds and the robot would pull to one side
        left, right = [math.copysign(max(MIN_ROLL_SPEED, abs(speed)), speed)
                       for speed in self.wheel_speeds]
        fl, rl, fr, rr = self.forward_mults
        self.set_wheels(left * fl, left * rl, right * fr, right * rr, 0)
    
    def strafe(self, speed):
        """Strafe with strafe calibration applied (positive = right)"""
        fl, rl, fr, rr = self.strafe_mults
        self.set_wheels(speed * fl, -speed * rl, -speed * fr, speed * rr)
    
    def move_for(self, duration, move, *speeds, clearance=None):
        """Move for a set time while watching the distance sensor.
        
        Stops early and returns False if the sensor stops answering, or if it
        sees something closer than clearance.
        """
        end = time.monotonic() + duration
        try:
            while time.monotonic() < end:
                if self.car.halted:
                    return False
                distance = self.sensor.get_distance()
                if distance is None:
                    self.note("→ No distance reading - stopping")
                    return False
                if clearance is not None and distance < clearance:
                    self.note(f"→ Blocked at {distance:.1f}cm - stopping early")
                    return False
                move(*speeds)
                time.sleep(0.05)
            return True
        finally:
            self.car.set_motor_model(0, 0, 0, 0)
    
    def turn(self, direction, duration=0.6):
        """Turn on the spot (no calibration needed for rotation)"""
        speed = -TURN_SPEED if direction == 'left' else TURN_SPEED
        return self.move_for(duration, self.car.set_motor_model, speed, speed, -speed, -speed)

    def measure(self, angle):
        """Point the head (degrees from straight ahead) and measure there"""
        wait = 0.12 + abs(self.servo_center + angle - self.servo_angle) / 400
        self.point_head(self.servo_center + angle)
        time.sleep(wait)
        start = time.monotonic()
        distance = None
        while distance is None and time.monotonic() - start < 0.4 and not self.car.halted:
            time.sleep(0.02)
            distance = self.sensor.get_distance(since=start)
        return distance or 0  # No reading = blocked
    
    def center_head(self):
        self.point_head(self.servo_center)
        self.head.side = None
        self.head.settled_at = time.monotonic() + 0.2
    
    def sidestep(self, direction, speed):
        """Slide sideways with the head turned that way, if there is room"""
        self.car.set_motor_model(0, 0, 0, 0)
        try:
            for side in (direction, 'left' if direction == 'right' else 'right'):
                if self.measure(-SIDE_ANGLE if side == 'left' else SIDE_ANGLE) >= SIDE_ROOM:
                    self.sidestep_direction = side
                    self.move_for(self.sidestep_time, self.strafe,
                                  -speed if side == 'left' else speed, clearance=STRAFE_CLEARANCE)
                    return
                if self.sidesteps > 1:
                    break  # Don't slide back to where it came from
            self.note("→ No room to sidestep")
            self.sidesteps = MAX_SIDESTEPS
        finally:
            self.center_head()
            self.look_until = time.monotonic() + LOOK_TIME
    
    def look_ahead_now(self):
        """After a small turn: let the picture settle, then measure and take a picture"""
        time.sleep(0.12)
        start = time.monotonic()
        distance = None
        while distance is None and time.monotonic() - start < 0.4 and not self.car.halted:
            time.sleep(0.02)
            distance = self.sensor.get_distance(since=start)
        return distance or 0, self.camera.capture_array()
    
    @staticmethod
    def angle_between(before, after, direction):
        """How far the robot turned between two pictures (degrees), or None"""
        def small(frame):
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            return cv2.resize(gray, (160, 120), interpolation=cv2.INTER_AREA)[10:80]
        
        # Turning right moves the view left, so look for the right part of the
        # old picture in the new one (and the other way around)
        start = 100 if direction == 'right' else 10
        patch = small(before)[:, start:start + 50]
        if patch.std() < 8:
            return None  # A blank wall
        match = cv2.matchTemplate(small(after), patch, cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, _) = cv2.minMaxLoc(match)
        if score < 0.7:
            return None
        def bearing(x):
            return math.degrees(math.atan((x + 25 - 80) / (160 * 0.95)))
        angle = bearing(start) - bearing(x)
        return max(0.0, angle if direction == 'right' else -angle)
    
    def spot_person(self, frame):
        """Look for a person while stopped between turns.
        
        Returns where they are in the picture, from -1 (left) to 1 (right), or
        None. Checks a second picture, since up close it often misses people.
        """
        if not self.follow_people or time.monotonic() < self.ignore_people_until:
            return None
        height = PICTURE_SIZE[1]
        person = (self.find_person(self.detector.detect(frame), height) or
                  self.find_person(self.detector.detect(self.camera.capture_array()), height))
        if not person:
            return None
        # Make sure before stopping for them
        for _ in range(4):
            if self.car.halted:
                return None
            again = self.find_person(self.detector.detect(self.camera.capture_array()), height)
            if again:
                x1, _, x2, _ = again['bbox']
                return max(-1.0, min(1.0, (x1 + x2) / PICTURE_SIZE[0] - 1))
        return None
    
    def turn_until(self, direction, least, enough, most, max_steps=30):
        """Turn in short steps until there is enough room ahead.
        
        Turns at least and at most about this many degrees. Returns a list of
        (angle, distance ahead) for every step. Also stops if it sees a person to
        follow, and remembers where in self.spotted.
        """
        turned = 0
        steps = []
        _, before = self.look_ahead_now()
        self.spotted = self.spot_person(before)
        while turned < most and len(steps) < max_steps and self.spotted is None:
            if not self.turn(direction, TURN_PULSE):
                break
            distance, after = self.look_ahead_now()
            angle = self.angle_between(before, after, direction)
            if angle is None or not PULSE_LIMITS[0] <= angle <= PULSE_LIMITS[1]:
                angle = PULSE_ANGLE
            turned += angle
            before = after
            steps.append((turned, distance))
            self.spotted = self.spot_person(after)
            if turned >= least and distance >= enough:
                break
        return steps
    
    def survey(self):
        """Look around with the distance sensor and turn toward the most room"""
        self.car.set_motor_model(0, 0, 0, 0)
        going_nowhere = self.surveyed and self.drive_seconds < PROGRESS_TIME
        self.surveyed = True
        self.drive_seconds = 0
        self.spotted = None
        try:
            if going_nowhere:
                self.look_all_around()
                return
            
            room = [min(250, self.measure(angle)) for angle in SURVEY_ANGLES]
            self.point_head(self.servo_center)
            time.sleep(0.15)
            
            # Count the neighbors too: walls at an angle can wrongly look open
            scores = []
            for i, distance in enumerate(room):
                beside = room[max(0, i - 1):i] + room[i + 1:i + 2]
                scores.append((distance + sum(beside) / len(beside)) / 2)
            scores[SURVEY_ANGLES.index(0)] = -1  # Something is ahead already
            best = max(range(len(room)), key=lambda i: scores[i])
            direction = 'left' if SURVEY_ANGLES[best] < 0 else 'right'
            
            if scores[best] < SURVEY_OPEN:
                steps = self.turn_until(direction, TURN_AROUND, SURVEY_OPEN * 1.5, 330)
            else:
                enough = max(SURVEY_OPEN, 0.7 * min(room[best], 200))
                steps = self.turn_until(direction, 0, enough, 110)
            self.note(f"→ Room from left to right: {', '.join(f'{d:.0f}' for d in room)}cm - turned "
                  f"{direction} {steps[-1][0] if steps else 0:.0f} degrees in {len(steps)} steps, "
                  f"now {steps[-1][1] if steps else 0:.0f}cm ahead")
        finally:
            self.reset_state()
            self.center_head()
            # It just looked around, so it can set off without looking both ways
            now = time.monotonic()
            self.head.distances = {'left': (None, now), 'right': (None, now)}
            self.look_until = now + LOOK_TIME
            if self.spotted is not None:
                self.note("→ Saw a person while looking around")
                self.follow_offset = self.spotted
                self.follow_time = now
    
    def find_opening(self):
        """The way to where the person was is blocked: turn to an opening beside it"""
        self.car.set_motor_model(0, 0, 0, 0)
        side = 'left' if self.follow_offset < 0 else 'right'  # Where the person went
        other = 'left' if side == 'right' else 'right'
        self.spotted = None
        found = None
        try:
            # Past the corner, the person's side comes first
            for direction in (other, side) if self.openings == 1 else (side, other):
                sign = -1 if direction == 'left' else 1
                for angle in OPENING_ANGLES:
                    room = self.measure(sign * angle)
                    if room >= OPENING_ROOM:
                        found = direction, angle
                        break
                if found or self.car.halted:
                    break
            self.point_head(self.servo_center)
            time.sleep(0.2)
            if found:
                self.turn_until(found[0], 0, OPENING_ROOM, 90)
                self.note(f"→ Found a way around the corner, {found[1]} degrees to the {found[0]}")
            else:
                self.note("→ No way around the corner")
        finally:
            # Keep what it knows about the person, but not the old pictures
            keep = {name: getattr(self, name) for name in
                    ('follow_offset', 'person_gap', 'person_seen', 'person_bottoms',
                     'chase_left', 'openings')}
            self.reset_state()
            self.center_head()
            now = time.monotonic()
            self.look_until = now + LOOK_TIME
            self.follow_time = now
            if self.spotted is not None:
                self.follow_offset = self.spotted
            else:
                vars(self).update(keep)
                self.chase_time = now
                self.follow_time = now - PERSON_LOST_TIME
                if not found:
                    self.chase_left = 0
    
    def look_all_around(self):
        """Turn in a full circle, then go where there is the most room"""
        direction = random.choice(('left', 'right'))
        steps = self.turn_until(direction, 0, 9999, 360, FULL_CIRCLE)
        if len(steps) < 5 or self.spotted is not None:
            return
        room = [min(250, distance) for _, distance in steps]
        count = len(room)
        scores = [(2 * room[i] + room[i - 1] + room[(i + 1) % count]) / 4 for i in range(count)]
        # Keep turning until it faces somewhere about that open. Skip a random
        # part first, or it could go back and forth between two places forever
        goal = 0.75 * max(scores)
        done = self.turn_until(direction, random.uniform(0, 180), goal, 540)
        self.note(f"→ Looked all around: {', '.join(f'{d:.0f}' for d in room)}cm - wanted "
              f"{goal:.0f}cm, now {done[-1][1] if done else 0:.0f}cm ahead")
    
    def scan_for_best_direction(self):
        """Scan left and right to find the clearest path"""
        print("Scanning for best escape direction...")
        
        directions = []
        
        # Scan left
        print("Looking left...")
        self.move_servo_gradually(self.servo_left)
        time.sleep(0.8)
        
        for _ in range(2):
            frame_left = self.camera.capture_array()
            time.sleep(0.1)
        
        detections_left = self.detector.detect(frame_left)
        distance_left = self.sensor.get_distance() or 0  # No reading = blocked
        
        obstacles_left = len(detections_left)
        score_left = distance_left - (obstacles_left * 20)
        directions.append(('left', score_left, obstacles_left, distance_left))
        
        # Return to center
        print("Returning to center...")
        self.move_servo_gradually(self.servo_center)
        time.sleep(0.4)
        
        # Scan right
        print("Looking right...")
        self.move_servo_gradually(self.servo_right)
        time.sleep(0.8)
        
        for _ in range(2):
            frame_right = self.camera.capture_array()
            time.sleep(0.1)
        
        detections_right = self.detector.detect(frame_right)
        distance_right = self.sensor.get_distance() or 0
        
        obstacles_right = len(detections_right)
        score_right = distance_right - (obstacles_right * 20)
        directions.append(('right', score_right, obstacles_right, distance_right))
        
        # Return to center
        print("Returning to center...")
        self.move_servo_gradually(self.servo_center)
        time.sleep(0.3)
        
        best_direction = max(directions, key=lambda x: x[1])
        
        print(f"Left: {obstacles_left} obstacles, {distance_left:.1f}cm, score: {score_left:.1f}")
        print(f"Right: {obstacles_right} obstacles, {distance_right:.1f}cm, score: {score_right:.1f}")
        print(f"Choosing: {best_direction[0]}")
        
        return best_direction[0]
    
    def navigate_around_obstacle(self, obstacle_name=None):
        """Navigate around a small obstacle using strafing"""
        print(f"╔══════════════════════════════════════╗")
        print(f"║ NAVIGATING AROUND: {obstacle_name or 'obstacle':^17} ║")
        print(f"╚══════════════════════════════════════╝")
        
        try:
            # Step 1: Back up (there is no rear sensor, so keep this short)
            self.note("→ Backing up...")
            if not self.move_for(0.6, self.drive, -BACKUP_SPEED, -BACKUP_SPEED):
                return
            time.sleep(0.2)
            
            # Step 2: Scan for best direction
            best_direction = self.scan_for_best_direction()
            
            # Step 3: Strafe, with the sensor turned toward that side
            self.note(f"→ STRAFING {best_direction.upper()}...")
            left = best_direction == 'left'
            self.move_servo_gradually(self.servo_left if left else self.servo_right)
            time.sleep(0.4)
            clear = self.move_for(0.8, self.strafe, -1200 if left else 1200,
                                  clearance=STRAFE_CLEARANCE)
            self.move_servo_gradually(self.servo_center)
            time.sleep(0.4)
            
            if not clear:
                self.turn('right' if left else 'left')
                return
            
            # Step 4: Move forward
            self.note("→ Moving forward...")
            if self.move_for(0.6, self.drive, CRUISE_SPEED, CRUISE_SPEED, clearance=SAFE_DISTANCE):
                print("✓ Navigation complete!\n")
        finally:
            self.reset_state()
    
    def reorient(self):
        """Full reorientation when stuck or facing large obstacle"""
        print("╔══════════════════════════════╗")
        print("║   FULL REORIENTATION MODE    ║")
        print("╚══════════════════════════════╝")
        
        self.car.set_motor_model(0, 0, 0, 0)
        if self.move_for(BACKUP_TIME, self.drive, -BACKUP_SPEED, -BACKUP_SPEED):
            time.sleep(0.2)
            self.survey()
            print("✓ Reorientation complete!\n")
        else:
            self.reset_state()
    
    def execute_action(self, action, speed, position=None, detected_object=None, distance=None):
        """Execute the decided action with wheel calibration"""
        if action == "CONTINUE" and (distance is None or distance < SLOW_DISTANCE):
            speed = SLOW_SPEED
        
        if action in ("STOP", "LOOK"):
            self.car.set_motor_model(0, 0, 0, 0)
        
        elif action == "VEER":
            # position is the side to steer toward: slow the wheels on that side
            if position == "left":
                self.drive(VEER_INNER_SPEED, speed)
            else:
                self.drive(speed, VEER_INNER_SPEED)
        
        elif action == "TURN":
            self.turn(position, FACE_STEP if detected_object in SMALL_TURNS else TURN_STEP)
        
        elif action == "SIDESTEP":
            self.sidestep(position, speed)
        
        elif action == "FOLLOW":
            offset = position or 0
            if speed:
                # Speed up the wheels on the far side to turn toward the person
                steer = offset * FOLLOW_STEER
                self.drive(max(MIN_ROLL_SPEED, speed + steer),
                           max(MIN_ROLL_SPEED, speed - steer))
            else:
                self.car.set_motor_model(0, 0, 0, 0)
        
        else:  # AVOID, CONTINUE, PASS, CHASE
            self.drive(speed, speed)

    def log_details(self, floor_objects):
        """The same numbers as follow_details, for the drive log"""
        details = {'floor_ft': ' '.join(str(feet(t['distance'])) for t in floor_objects[:2])}
        if self.person_seen is not None:
            details.update(person_ft=feet(self.person_gap), person_near='yes' if self.near else 'no',
                           person_reach=f"{np.median(self.person_bottoms):.2f}")
        return details
    
    def follow_details(self, floor_objects):
        """Extra numbers for the printed lines, to see why it did something"""
        if self.person_seen is None:
            return ""
        near = ", near" if self.near else ""
        bottom = np.median(self.person_bottoms)
        floor = "".join(f", floor {thing['distance']:.0f}cm" for thing in floor_objects[:2])
        return f" (person {self.person_gap:.0f}cm/{bottom:.2f}{near}{floor})"
    
    def draw_detections(self, frame, detections):
        """Draw bounding boxes and labels on frame"""
        for detection in detections:
            bbox = detection['bbox']
            label = f"{detection['class']}: {detection['confidence']:.2f}"
            
            cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)
            
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            cv2.rectangle(frame, (bbox[0], bbox[1] - label_size[1] - 10),
                         (bbox[0] + label_size[0], bbox[1]), (0, 255, 0), -1)
            
            cv2.putText(frame, label, (bbox[0], bbox[1] - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        
        return frame
    
    def drive_manually(self, move, fast, distance):
        """Do what the dashboard asks. Returns text to show on the phone"""
        speed = MANUAL_FAST if fast else MANUAL_SLOW
        if move is None:
            self.car.set_motor_model(0, 0, 0, 0)
            return "Ready to drive"
        if move == 'forward' and (distance is None or distance < SAFE_DISTANCE):
            self.car.set_motor_model(0, 0, 0, 0)
            return "Too close to go forward" if distance else "No distance reading"
        
        if move in ('forward', 'back'):
            self.drive(*[speed if move == 'forward' else -speed] * 2)
        elif move in ('left', 'right'):
            self.strafe(SIDESTEP_SPEED if move == 'right' else -SIDESTEP_SPEED)
        else:
            turn = speed if move == 'turn_right' else -speed
            self.set_wheels(turn, turn, -turn, -turn)
        return "Driving"
    
    def run(self, dashboard=None):
        """Main control loop"""
        print("Starting robot control system...")
        print("Press Ctrl+C to quit\n" if dashboard else "Press 'q' to quit\n")
        last_mode = None
        last_status = None
        frames = person_frames = 0
        seconds = 0.001  # Time spent driving itself, for the summary
        last_frame = None
        
        try:
            while True:
                taken = time.monotonic()
                frame = self.camera.capture_array()
                
                mode = dashboard.mode if dashboard else 'auto'
                if mode != last_mode:
                    self.follow_people = mode != 'explore'
                    self.reset_state()
                    last_status = None
                    last_mode = mode
                    if self.log:
                        self.log.set_mode(mode)
                if mode not in ('auto', 'explore'):
                    last_frame = None
                    distance = self.sensor.get_distance()
                    if mode == 'manual':
                        text = self.drive_manually(*dashboard.current_move(), distance)
                    else:
                        self.car.set_motor_model(0, 0, 0, 0)
                        text = "Stopped"
                    if self.log:
                        self.log.tick(self.car.moving)
                    dashboard.publish(frame, text=text, feet=distance and distance / 30.48)
                    continue
                
                detections = self.detector.detect(frame)
                now = time.monotonic()
                if last_frame is not None:
                    seconds += now - last_frame
                last_frame = now
                frames += 1
                sees_person = self.find_person(detections, frame.shape[0]) is not None
                person_frames += sees_person
                decision, distance, floor_objects = self.think(frame, detections, taken)
                action, speed, detected_object, position = decision
                
                # Execute action
                if action == "REORIENT":
                    self.reorient()
                
                elif action == "SURVEY":
                    self.survey()
                
                elif action == "OPENING":
                    self.find_opening()
                
                elif action == "NAVIGATE_AROUND":
                    self.navigate_around_obstacle(detected_object)
                
                else:
                    self.execute_action(action, speed, position, detected_object, distance)
                
                # Keep a picture of what it's avoiding, to check for false alarms
                if self.log and detected_object == 'object on the floor' and action in ONE_TIME:
                    self.log.picture(frame, action)
                
                # Print a line when something changes, not on every frame
                shown = "unknown" if distance is None else f"{distance:.1f}cm"
                status = (action, detected_object, speed != 0)
                if status != last_status or action in ONE_TIME:
                    where = f", going {position}" if action in ("VEER", "TURN", "SIDESTEP") else ""
                    print(f"{action}{holding_text(action, speed)}: {detected_object or 'nothing detected'}"
                          f"{where} - Distance: {shown}{self.follow_details(floor_objects)}")
                    last_status = status
                    if self.log:
                        self.log.action(action, detected_object, position if where else None,
                                        distance_ft=feet(distance), **self.log_details(floor_objects))
                if self.log:
                    self.log.tick(self.car.moving or action in ONE_TIME, sees_person)
                
                # Draw detections
                display_frame = self.draw_detections(frame.copy(), detections)
                for thing in floor_objects:
                    x1, y1, x2, y2 = thing['box']
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 140, 255), 2)
                
                cv2.putText(display_frame, f"Distance: {shown}", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(display_frame, f"Action: {action}", 
                           (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                if dashboard:
                    text = f"{action.replace('_', ' ').capitalize()}{holding_text(action, speed)}"
                    if detected_object:
                        text += f": {detected_object}"
                    elif action == "CONTINUE":
                        text = "Looking for you" if self.follow_people else "Exploring"
                    dashboard.publish(display_frame, text=text, feet=distance and distance / 30.48)
                    continue
                
                cv2.imshow('Robot View', display_frame)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                
        except KeyboardInterrupt:
            print("\nStopping robot...")
        finally:
            self.car.close()
            if self.log:
                self.log.close()
            self.sensor.close()
            self.camera.stop()
            if dashboard:
                dashboard.close()
            else:
                cv2.destroyAllWindows()
            print(f"Ran {seconds:.0f}s at {frames / seconds:.1f} frames per second, "
                  f"person in view {100 * person_frames / max(1, frames):.0f}% of the time")
            print("Robot stopped successfully")

if __name__ == '__main__':
    # Closing the terminal or stopping the process must also stop the wheels
    def stop(signum, frame):
        raise KeyboardInterrupt
    
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGHUP, stop)
    
    controller = RobotController()
    controller.log = DriveLog()
    if '--dashboard' in sys.argv:
        from dashboard import Dashboard, PORT, home_address
        dashboard = Dashboard(controller.car, log=controller.log)
        print(f"\nOn your phone, open  http://{home_address()}:{PORT}")
        print(f"PIN: {dashboard.pin}\n")
        controller.run(dashboard)
    else:
        controller.run()
