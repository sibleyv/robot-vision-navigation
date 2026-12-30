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
import time

# Add Freenove code to path and import their modules
import sys
sys.path.append('/home/vince/Freenove_4WD_Smart_Car_Kit_for_Raspberry_Pi/Code/Server')

# Import Freenove motor/servo modules
import robot_motors
import servo
from distance_sensor import RobotDistanceSensor
from floor_check import FloorCheck

# Distance thresholds (in cm)
SAFE_DISTANCE = 30      # Stop
TURN_DISTANCE = 50      # Turn away on the spot, even if the camera sees nothing
TURN_CLEAR = 65         # Keep turning until there is this much room
VEER_DISTANCE = 100     # Ignore obstacles farther away than this
STRAFE_CLEARANCE = 20   # Stop strafing if something is this close
FOLLOW_DISTANCE = 45    # Stay this far from a person
FOLLOW_RESUME = 55      # After stopping, wait for this much room to move again

# Camera head tilt. Below about 90 the distance sensor picks up the floor
# (it read 60cm no matter what was ahead); much higher misses low obstacles.
HEAD_TILT = 90

# Following a person
PERSON_CONFIDENCE = 0.4
PERSON_WIDTH_CM = 23000  # Distance in cm = this / width in the picture (measured
                         # at 2, 3 and 5 feet; the sensor can miss loose clothing)
FACE_DISTANCE = 90       # Closer than this, turn to face them before driving
PERSON_FLOOR_LINE = 0.5  # People reach below this part of the picture; posters don't
FOLLOW_MIN_SPEED = 500
FOLLOW_MAX_SPEED = 1000
FOLLOW_STEER = 500      # How hard to steer while driving
FOLLOW_LOST_TIME = 0.5  # Keep going this long if detection drops out

# Sidestepping things on the floor, recognized or not (see floor_check.py)
FLOOR_DISTANCE = 60     # Sidestep things closer than this (cm)
FLOOR_HALF_WIDTH = 16   # Half the robot's width plus some room (cm)
FLOOR_MAX_WIDTH = 45    # Wider things are left to TURN and STOP (cm)
PERSON_FEET = 30        # Things this close to a person's distance are their feet (cm)
SIDESTEP_SPEED = 1200
SIDESTEP_STEP = 0.3     # Seconds per sidestep
MAX_SIDESTEPS = 8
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
VEER_SPEED = 950        # Outer wheels
VEER_INNER_SPEED = 500  # Inner wheels
TURN_SPEED = 1500       # Turning on the spot
MANUAL_SLOW = 900       # Driving from the dashboard
MANUAL_FAST = 1300
SLOW_DISTANCE = 120     # Closer than this (cm), drive slowly
SLOW_SPEED = 550
PASS_SPEED = 600        # Driving past something it sidestepped

# Timing (in seconds)
MOTOR_WATCHDOG = 0.7    # Stop the wheels if the program hangs this long
SMALL_WAIT = 0.4        # Wait before going around a small object
LARGE_WAIT = 1.0        # Wait before turning away from a large object
PERSON_WAIT = 3.0       # Wait for a person to move before turning away
STUCK_TIME = 2.6        # Driving without the view or the distance changing
STUCK_DISTANCE = 3      # Distance changes smaller than this (cm) don't count
TURN_STEP = 0.2         # Turn this long, then stop and look
FACE_STEP = 0.12        # Smaller step, to face a person
LOOK_TIME = 0.4         # Time to look after each step (moving blurs the picture)
MAX_TURN_STEPS = 10     # Turning this many steps without finding room means stuck
MAYBE_PERSON_TIME = 1.5 # Longest wait to confirm a possible person
SEARCH_TIME = 15.0      # Look around this long for a person who disappeared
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
        
        self.floor = FloorCheck()
        self.reset_state()
        
        # Initialize camera
        self.camera = Picamera2()
        config = self.camera.create_preview_configuration(
            main={"size": (640, 480), "format": "RGB888"}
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
        self.turn_direction = None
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
        self.sidestep_direction = None
        self.pass_until = 0
        self.wheel_speeds = None      # Current [left, right] while driving
        self.push_until = 0
        self.drive_time = 0
        self.follow_offset = 0
        self.follow_gap = 0
        self.width_gaps = []
        self.holding = False
        self.follow_time = None
    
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
                  and d['bbox'][3] > frame_height * PERSON_FLOOR_LINE]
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
        person_distance = float(np.median(self.width_gaps)) if following and self.width_gaps else None
        blocker = self.floor_blocker(floor_objects, person_distance)
        self.floor_history = (self.floor_history + [blocker is not None])[-4:]
        seen = sum(self.floor_history)
        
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
        
        if self.sidesteps >= MAX_SIDESTEPS:
            print("→ Could not sidestep it - REORIENT")
            return "REORIENT", 0, 'object on the floor', None
        
        if self.sidesteps == 0:
            # Go whichever way is shorter, and stick with it
            shift_left = FLOOR_HALF_WIDTH - blocker['left']
            shift_right = FLOOR_HALF_WIDTH + blocker['right']
            self.sidestep_direction = 'left' if shift_left < shift_right else 'right'
        self.sidesteps += 1
        self.floor_history = []
        return "SIDESTEP", SIDESTEP_SPEED, 'object on the floor', self.sidestep_direction
    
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
        if action == "TURN":
            step = FACE_STEP if decision[2] == 'person' else TURN_STEP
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
        
        person = self.find_person(detections, frame_height)
        # Drop posters and other "people" who aren't on the floor
        detections = [d for d in detections if d['class'] != 'person'] + ([person] if person else [])
        self.update_detection_history(detections)
        obstacle = self.find_obstacle(detections, distance, frame_height, frame_width, person)
        
        nearby = obstacle or (person if distance < VEER_DISTANCE else None)
        if nearby:
            self.last_detected_object = nearby['class']
            self.last_detected_time = now
        elif now - self.last_detected_time > MEMORY_TIME:
            self.last_detected_object = None
        
        # CASE 2: STUCK (driving, but the distance or the view isn't changing)
        if self.distance_is_stuck(distance, now):
            print(f"→ Distance stuck at {distance:.1f}cm - REORIENT")
            return "REORIENT", 0, None, None
        
        if self.driving and not is_moving:
            if self.stuck_since is None:
                self.stuck_since = now
            elif now - self.stuck_since > STUCK_TIME:
                print("→ Motion stuck - REORIENT")
                return "REORIENT", 0, None, None
        else:
            self.stuck_since = None
        
        # CASE 3: SOMETHING ON THE FLOOR IN THE WAY - sidestep it
        following = self.follow_time is not None
        avoid = self.avoid_floor_object(floor_objects, distance, following, now)
        if avoid:
            if following:
                # Don't give up on the person while going around
                self.follow_time = now
            self.stopped_since = None
            return avoid
        
        # The distance sensor may be seeing something low beside the path
        beside = any(abs(thing['distance'] - distance) < 20 and
                     (person is None or not self.width_gaps or
                      thing['distance'] < np.median(self.width_gaps) - PERSON_FEET)
                     for thing in floor_objects if not thing['wide'])
        
        # CASE 4: FOLLOW A PERSON
        just_followed = self.follow_time is not None and now - self.follow_time < PERSON_LOST_TIME
        if person and (just_followed or self.is_persistent_object('person')):
            x1, _, x2, _ = person['bbox']
            offset = max(-1.0, min(1.0, (x1 + x2) / frame_width - 1))
            self.follow_offset = offset
            self.follow_time = now
            self.stopped_since = None
            self.maybe_person_since = None
            self.turn_steps = 0
            # The width jumps around between frames, so use the middle of the last few
            self.width_gaps = (self.width_gaps + [PERSON_WIDTH_CM / max(1, x2 - x1)])[-7:]
            gap = float(np.median(self.width_gaps))
            if not beside or distance < SAFE_DISTANCE:
                gap = min(gap, distance)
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
        
        # Lost them: wait a moment, then look around instead of driving off
        if self.follow_time is not None:
            lost_for = now - self.follow_time
            if lost_for > PERSON_LOST_TIME:
                self.holding = False
                self.width_gaps = []
            speed = 0 if self.holding else self.follow_speed(min(distance, self.follow_gap))
            if speed and lost_for < FOLLOW_LOST_TIME:
                return "FOLLOW", speed, 'person', self.follow_offset
            if lost_for < PERSON_LOST_TIME or (looking and lost_for < SEARCH_TIME):
                return "LOOK", 0, 'lost the person', None
            if lost_for < SEARCH_TIME:
                # Search toward the side where they were last seen
                return "TURN", TURN_SPEED, 'lost the person', 'left' if self.follow_offset < 0 else 'right'
            print("→ Person not found - exploring")
            self.follow_time = None
        
        # CASE 5: STOPPED (something closer than SAFE_DISTANCE)
        if distance < SAFE_DISTANCE:
            if self.stopped_since is None:
                self.stopped_since = now
            waited = now - self.stopped_since
            stopped_object = self.last_detected_object
            
            if stopped_object and not self.is_large_object(stopped_object):
                if waited > SMALL_WAIT:
                    print(f"→ Small object '{stopped_object}' - NAVIGATE_AROUND")
                    return "NAVIGATE_AROUND", 0, stopped_object, None
            elif waited > (PERSON_WAIT if stopped_object == 'person' else LARGE_WAIT):
                print(f"→ {stopped_object or 'Unknown obstacle'} - REORIENT")
                return "REORIENT", 0, stopped_object, None
            
            return "STOP", 0, stopped_object, None
        
        self.stopped_since = None
        
        # CASE 6: TOO CLOSE TO DRIVE PAST - turn on the spot until there is room.
        # Trust the distance sensor here: the camera often loses nearby objects.
        # Small objects are left to NAVIGATE_AROUND.
        seen = self.last_detected_object
        small_ahead = seen is not None and not self.is_large_object(seen)
        if self.turn_steps and distance >= TURN_CLEAR and not looking:
            self.turn_steps = 0
        
        if self.turn_steps or (distance < TURN_DISTANCE and not small_ahead):
            if self.turn_steps == 0:
                # Look first: this could be a person
                self.turn_steps = 1
                self.turn_direction = self.away_from(obstacle, frame_width)
                self.look_until = now + LOOK_TIME
                looking = True
            if looking:
                return "LOOK", 0, seen, None
            if self.turn_steps > MAX_TURN_STEPS:
                print("→ No room found by turning - REORIENT")
                return "REORIENT", 0, seen, None
            self.turn_steps += 1
            return "TURN", TURN_SPEED, seen, self.turn_direction
        
        # CASE 7: OBSTACLE NEARBY - veer around it
        if obstacle and self.is_persistent_object(obstacle['class']):
            return "VEER", VEER_SPEED, obstacle['class'], self.away_from(obstacle, frame_width)
        
        # CASE 8: PETS - back away
        for detection in detections:
            if detection['class'] in ('cat', 'dog'):
                return "AVOID", -BACKUP_SPEED, detection['class'], None
        
        # CASE 9: CLEAR PATH
        return "CONTINUE", CRUISE_SPEED, None, None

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
                    print("→ No distance reading - stopping")
                    return False
                if clearance is not None and distance < clearance:
                    print(f"→ Blocked at {distance:.1f}cm - stopping early")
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
            print("→ Backing up...")
            if not self.move_for(0.6, self.drive, -BACKUP_SPEED, -BACKUP_SPEED):
                return
            time.sleep(0.2)
            
            # Step 2: Scan for best direction
            best_direction = self.scan_for_best_direction()
            
            # Step 3: Strafe, with the sensor turned toward that side
            print(f"→ STRAFING {best_direction.upper()}...")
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
            print("→ Moving forward...")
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
        best_direction = self.scan_for_best_direction()
        
        try:
            if self.move_for(0.8, self.drive, -BACKUP_SPEED, -BACKUP_SPEED) and self.turn(best_direction):
                print("✓ Reorientation complete!\n")
        finally:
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
            self.turn(position, FACE_STEP if detected_object == 'person' else TURN_STEP)
        
        elif action == "SIDESTEP":
            self.move_for(SIDESTEP_STEP, self.strafe, -speed if position == "left" else speed)
        
        elif action == "FOLLOW":
            offset = position or 0
            if speed:
                # Speed up the wheels on the far side to turn toward the person
                steer = offset * FOLLOW_STEER
                self.drive(max(MIN_ROLL_SPEED, speed + steer),
                           max(MIN_ROLL_SPEED, speed - steer))
            else:
                self.car.set_motor_model(0, 0, 0, 0)
        
        else:  # AVOID, CONTINUE, PASS
            self.drive(speed, speed)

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
                frame = self.camera.capture_array()
                
                mode = dashboard.mode if dashboard else 'auto'
                if mode != last_mode:
                    self.reset_state()
                    last_status = None
                    last_mode = mode
                if mode != 'auto':
                    last_frame = None
                    distance = self.sensor.get_distance()
                    if mode == 'manual':
                        text = self.drive_manually(*dashboard.current_move(), distance)
                    else:
                        self.car.set_motor_model(0, 0, 0, 0)
                        text = "Stopped"
                    dashboard.publish(frame, text=text, feet=distance and distance / 30.48)
                    continue
                
                detections = self.detector.detect(frame)
                now = time.monotonic()
                if last_frame is not None:
                    seconds += now - last_frame
                last_frame = now
                frames += 1
                person_frames += self.find_person(detections, frame.shape[0]) is not None
                floor_objects = self.floor.find(frame)
                is_moving = self.detect_motion(frame)
                distance = self.sensor.get_distance()
                
                action, speed, detected_object, position = self.decide_action(
                    detections, distance, frame.shape, is_moving,
                    floor_objects=floor_objects
                )
                
                # Execute action
                if action == "REORIENT":
                    self.reorient()
                
                elif action == "NAVIGATE_AROUND":
                    self.navigate_around_obstacle(detected_object)
                
                else:
                    self.execute_action(action, speed, position, detected_object, distance)
                
                # Print a line when something changes, not on every frame
                shown = "unknown" if distance is None else f"{distance:.1f}cm"
                status = (action, detected_object, speed != 0)
                if status != last_status:
                    where = f", going {position}" if action in ("VEER", "TURN", "SIDESTEP") else ""
                    print(f"{action}{holding_text(action, speed)}: {detected_object or 'nothing detected'}"
                          f"{where} - Distance: {shown}")
                    last_status = status
                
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
                    dashboard.publish(display_frame, text=text, feet=distance and distance / 30.48)
                    continue
                
                cv2.imshow('Robot View', display_frame)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                
        except KeyboardInterrupt:
            print("\nStopping robot...")
        finally:
            self.car.close()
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
    if '--dashboard' in sys.argv:
        from dashboard import Dashboard, PORT, home_address
        dashboard = Dashboard(controller.car)
        print(f"\nOn your phone, open  http://{home_address()}:{PORT}")
        print(f"PIN: {dashboard.pin}\n")
        controller.run(dashboard)
    else:
        controller.run()
