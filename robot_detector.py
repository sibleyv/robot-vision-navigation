"""
Raspberry Pi Robot - Object Detection & Avoidance System
Combines MobileNet SSD object detection with ultrasound distance sensing
"""

import cv2
import numpy as np
from picamera2 import Picamera2
import time

# Add Freenove code to path and import their modules
import sys
sys.path.append('/home/vince/Freenove_4WD_Smart_Car_Kit_for_Raspberry_Pi/Code/Server')

# Import Freenove motor/servo modules
import robot_motors
import servo
import ultrasonic

# Distance thresholds (in cm)
SAFE_DISTANCE = 30
WARNING_DISTANCE = 50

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
        self.interpreter = tflite.Interpreter(model_path=model_path)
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
                        'frisbee', 'toy', 'cone', 'fire hydrant']
        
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
        self.sensor = ultrasonic.Ultrasonic()
        
        # Initialize motor controller
        self.car = robot_motors.Car()
        
        # Motor calibration for FORWARD movement
        # Adjust these if pulling left/right when going forward
        self.forward_mults = [1.0, 1.5, 1.0, 1.0]  # [FL, RL, FR, RR]
        
        # Motor calibration for STRAFING (from your calibration)
        self.strafe_mults = [1.05, 0.5, 1.05, 1.0]  # [FL, RL, FR, RR]
        
        # Initialize servo for camera pan
        self.servo = servo.Servo()
        self.servo_center = 90  # Center position
        self.servo_left = 45    # Look left
        self.servo_right = 135  # Look right
        
        # Track stuck state
        self.stopped_counter = 0
        self.slow_counter = 0
        self.max_stopped_time = 8  # Reduced - trigger actions faster
        self.max_slow_time = 50
        
        # Multi-frame tracking for object persistence
        self.detection_history = []
        self.history_length = 3
        
        # Motion detection for stuck detection
        self.previous_frame = None
        self.motion_threshold = 300
        self.stuck_counter = 0
        self.max_stuck_time = 20
        
        # Remember last detected object
        self.last_detected_object = None
        
        # Initialize camera
        self.camera = Picamera2()
        config = self.camera.create_preview_configuration(
            main={"size": (640, 480), "format": "RGB888"}
        )
        self.camera.configure(config)
        self.camera.start()
        time.sleep(2)
        
        # Set servo to center position
        self.servo.set_servo_pwm('0', self.servo_center)
    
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
        if len(self.detection_history) < 2:
            return True
        recent_count = self.count_recent_detections(object_class)
        return recent_count >= 2
    
    def detect_motion(self, current_frame):
        """Detect if the robot is actually moving by comparing frames"""
        gray_current = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
        
        if self.previous_frame is None:
            self.previous_frame = gray_current
            return True
        
        frame_diff = cv2.absdiff(self.previous_frame, gray_current)
        motion_pixels = np.sum(frame_diff > 30)
        
        self.previous_frame = gray_current
        
        return motion_pixels > self.motion_threshold
    
    def get_object_position_in_frame(self, detection, frame_width):
        """Determine if object is on left, center, or right of frame"""
        bbox = detection['bbox']
        obj_center_x = (bbox[0] + bbox[2]) / 2
        
        left_boundary = frame_width * 0.33
        right_boundary = frame_width * 0.67
        
        if obj_center_x < left_boundary:
            return "left"
        elif obj_center_x > right_boundary:
            return "right"
        else:
            return "center"
    
    def is_object_in_path(self, detections, frame_height, frame_width):
        """Check if any object is in the robot's path"""
        path_top = frame_height * 0.5
        path_left = frame_width * 0.2
        path_right = frame_width * 0.8
        
        for detection in detections:
            bbox = detection['bbox']
            obj_center_x = (bbox[0] + bbox[2]) / 2
            obj_bottom_y = bbox[3]
            
            if (obj_bottom_y > path_top and 
                path_left < obj_center_x < path_right):
                return True, detection['class']
        
        return False, None
    
    def is_large_object(self, obj_name):
        """Check if object is large (furniture/walls) vs small (navigable)"""
        if not obj_name:
            return False
        
        large_objects = ['couch', 'chair', 'dining table', 'bed', 'toilet', 
                       'desk', 'bench', 'refrigerator', 'oven', 'tv',
                       'person', 'dog', 'cat', 'bicycle', 'car', 'motorcycle',
                       'airplane', 'bus', 'train', 'truck', 'boat']
        
        return any(large_obj in obj_name.lower() for large_obj in large_objects)
    
    def decide_action(self, detections, distance, frame_shape, is_moving):
        """Decide robot action - SIMPLIFIED LOGIC"""
        frame_height, frame_width = frame_shape[:2]
        
        self.update_detection_history(detections)
        
        # Find what's in our path
        object_in_path, object_class = self.is_object_in_path(detections, frame_height, frame_width)
        
        # Remember any object we detect
        if object_class:
            self.last_detected_object = object_class
        
        # CASE 1: STOPPED (distance < 30cm)
        if distance < SAFE_DISTANCE:
            self.stopped_counter += 1
            self.slow_counter = 0
            self.stuck_counter = 0
            
            # Determine what we're stopped against
            stopped_object = object_class if object_class else self.last_detected_object
            
            print(f"[DEBUG] Stopped. Object: {stopped_object}, Counter: {self.stopped_counter}")
            
            # If we know what we're stopped against
            if stopped_object:
                if self.is_large_object(stopped_object):
                    # Large object - wait then reorient
                    if self.stopped_counter > self.max_stopped_time:
                        print(f"→ Large object '{stopped_object}' - REORIENT")
                        return "REORIENT", 0, None, None
                else:
                    # Small/medium object - navigate around after brief wait
                    if self.stopped_counter > 2:
                        print(f"→ Small object '{stopped_object}' - NAVIGATE_AROUND")
                        return "NAVIGATE_AROUND", 0, stopped_object, None
            else:
                # Don't know what it is - assume wall after longer wait
                if self.stopped_counter > self.max_stopped_time:
                    print("→ Unknown obstacle - REORIENT")
                    return "REORIENT", 0, None, None
            
            return "STOP", 0, None, None
        
        # CASE 2: STUCK (not moving even though motors running)
        if not is_moving:
            self.stuck_counter += 1
            if self.stuck_counter > self.max_stuck_time:
                print(f"→ Motion stuck ({self.stuck_counter} frames) - REORIENT")
                self.stuck_counter = 0
                return "REORIENT", 0, None, None
        else:
            self.stuck_counter = 0
        
        # CASE 3: OBJECT IN PATH (but not stopped yet)
        if object_in_path:
            path_obstacle = None
            obstacle_position = None
            
            for detection in detections:
                bbox = detection['bbox']
                obj_center_x = (bbox[0] + bbox[2]) / 2
                obj_bottom_y = bbox[3]
                
                path_top = frame_height * 0.5
                path_left = frame_width * 0.2
                path_right = frame_width * 0.8
                
                if (obj_bottom_y > path_top and path_left < obj_center_x < path_right):
                    if self.is_persistent_object(detection['class']):
                        path_obstacle = detection
                        obstacle_position = self.get_object_position_in_frame(detection, frame_width)
                        break
            
            if path_obstacle:
                obj_class = path_obstacle['class']
                self.stopped_counter = 0
                self.slow_counter += 1
                
                # If veering for too long and not moving, navigate around
                if self.slow_counter > self.max_slow_time and not is_moving:
                    print(f"→ Stuck veering around '{obj_class}' - NAVIGATE_AROUND")
                    return "NAVIGATE_AROUND", 0, obj_class, None
                
                # Otherwise veer
                if distance < WARNING_DISTANCE:
                    return "VEER", 350, obj_class, obstacle_position
                else:
                    return "VEER", 450, obj_class, obstacle_position
        
        # CASE 4: SPECIAL BEHAVIORS (person, pets)
        self.stopped_counter = 0
        self.slow_counter = 0
        
        for detection in detections:
            obj_class = detection['class'].lower()
            
            if 'person' in obj_class:
                return "FOLLOW", 800, detection['class'], None
            
            if 'cat' in obj_class or 'dog' in obj_class:
                return "AVOID", -400, detection['class'], None
        
        # CASE 5: CLEAR PATH
        return "CONTINUE", 600, None, None
    
    def move_servo_gradually(self, target_angle, step_size=15, step_delay=0.08):
        """Move servo gradually to target angle"""
        current_angle = self.servo_center
        
        if target_angle < current_angle:
            angles = range(current_angle, target_angle - 1, -step_size)
        else:
            angles = range(current_angle, target_angle + 1, step_size)
        
        for angle in angles:
            self.servo.set_servo_pwm('0', angle)
            time.sleep(step_delay)
        
        self.servo.set_servo_pwm('0', target_angle)
        time.sleep(step_delay)
    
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
        distance_left = self.sensor.get_distance()
        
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
        distance_right = self.sensor.get_distance()
        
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
        
        # Step 1: Back up (with calibration)
        print("→ Backing up...")
        fl = int(-700 * self.forward_mults[0])
        rl = int(-700 * self.forward_mults[1])
        fr = int(-700 * self.forward_mults[2])
        rr = int(-700 * self.forward_mults[3])
        self.car.set_motor_model(fl, rl, fr, rr)
        time.sleep(0.6)
        
        self.car.set_motor_model(0, 0, 0, 0)
        time.sleep(0.2)
        
        # Step 2: Scan for best direction
        best_direction = self.scan_for_best_direction()
        
        # Step 3: STRAFE sideways (with strafe calibration)
        if best_direction == 'left':
            print("→ STRAFING LEFT...")
            fl = int(-1200 * self.strafe_mults[0])
            rl = int(1200 * self.strafe_mults[1])
            fr = int(1200 * self.strafe_mults[2])
            rr = int(-1200 * self.strafe_mults[3])
            self.car.set_motor_model(fl, rl, fr, rr)
            time.sleep(0.8)
        else:
            print("→ STRAFING RIGHT...")
            fl = int(1200 * self.strafe_mults[0])
            rl = int(-1200 * self.strafe_mults[1])
            fr = int(-1200 * self.strafe_mults[2])
            rr = int(1200 * self.strafe_mults[3])
            self.car.set_motor_model(fl, rl, fr, rr)
            time.sleep(0.8)
        
        # Step 4: Move forward (with calibration)
        print("→ Moving forward...")
        fl = int(900 * self.forward_mults[0])
        rl = int(900 * self.forward_mults[1])
        fr = int(900 * self.forward_mults[2])
        rr = int(900 * self.forward_mults[3])
        self.car.set_motor_model(fl, rl, fr, rr)
        time.sleep(0.6)
        
        self.car.set_motor_model(0, 0, 0, 0)
        time.sleep(0.1)
        
        # Reset counters
        self.stopped_counter = 0
        self.slow_counter = 0
        self.stuck_counter = 0
        
        print("✓ Navigation complete!\n")
    
    def reorient(self):
        """Full reorientation when stuck or facing large obstacle"""
        print("╔══════════════════════════════╗")
        print("║   FULL REORIENTATION MODE    ║")
        print("╚══════════════════════════════╝")
        
        best_direction = self.scan_for_best_direction()
        
        # Back up (with calibration)
        fl = int(-800 * self.forward_mults[0])
        rl = int(-800 * self.forward_mults[1])
        fr = int(-800 * self.forward_mults[2])
        rr = int(-800 * self.forward_mults[3])
        self.car.set_motor_model(fl, rl, fr, rr)
        time.sleep(0.8)
        
        # Turn (no calibration needed for rotation)
        if best_direction == 'left':
            self.car.set_motor_model(-1500, -1500, 1500, 1500)
        else:
            self.car.set_motor_model(1500, 1500, -1500, -1500)
        
        time.sleep(0.6)
        
        self.car.set_motor_model(0, 0, 0, 0)
        time.sleep(0.2)
        
        self.stopped_counter = 0
        self.slow_counter = 0
        self.stuck_counter = 0
        
        print("✓ Reorientation complete!\n")
    
    def execute_action(self, action, speed, obstacle_position=None):
        """Execute the decided action with wheel calibration"""
        if action == "STOP":
            self.car.set_motor_model(0, 0, 0, 0)
        
        elif action == "VEER":
            if obstacle_position == "left":
                left_speed = int(speed * 0.5)
                right_speed = int(speed * 1.0)
            elif obstacle_position == "right":
                left_speed = int(speed * 1.0)
                right_speed = int(speed * 0.5)
            else:
                left_speed = int(speed * 0.6)
                right_speed = int(speed * 1.0)
            
            # Apply forward calibration
            fl = int(right_speed * self.forward_mults[0])
            rl = int(right_speed * self.forward_mults[1])
            fr = int(left_speed * self.forward_mults[2])
            rr = int(left_speed * self.forward_mults[3])
            self.car.set_motor_model(fl, rl, fr, rr)
        
        elif action in ["FOLLOW", "AVOID", "SLOW", "CONTINUE"]:
            # Apply forward calibration for straight movement
            fl = int(speed * self.forward_mults[0])
            rl = int(speed * self.forward_mults[1])
            fr = int(speed * self.forward_mults[2])
            rr = int(speed * self.forward_mults[3])
            self.car.set_motor_model(fl, rl, fr, rr)
    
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
    
    def run(self):
        """Main control loop"""
        print("Starting robot control system...")
        print("Press 'q' to quit\n")
        
        try:
            while True:
                frame = self.camera.capture_array()
                detections = self.detector.detect(frame)
                is_moving = self.detect_motion(frame)
                distance = self.sensor.get_distance()
                
                action, speed, detected_object, obstacle_position = self.decide_action(
                    detections, distance, frame.shape, is_moving
                )
                
                # Execute action
                if action == "REORIENT":
                    self.reorient()
                
                elif action == "NAVIGATE_AROUND":
                    self.navigate_around_obstacle(detected_object)
                
                elif action == "STOP":
                    self.execute_action(action, speed)
                
                elif action == "FOLLOW":
                    self.execute_action(action, speed)
                    print(f"FOLLOWING {detected_object}")
                
                elif action == "AVOID":
                    self.execute_action(action, speed)
                    print(f"AVOIDING {detected_object}")
                
                elif action == "VEER":
                    self.execute_action(action, speed, obstacle_position)
                    direction = obstacle_position if obstacle_position else "ahead"
                    print(f"VEERING around {detected_object} on {direction} - Distance: {distance:.1f}cm")
                
                elif action == "SLOW":
                    self.execute_action(action, speed)
                    print(f"SLOWING for {detected_object} - Distance: {distance:.1f}cm")
                
                else:  # CONTINUE
                    self.execute_action(action, speed)
                
                # Draw detections
                display_frame = self.draw_detections(frame.copy(), detections)
                
                cv2.putText(display_frame, f"Distance: {distance:.1f}cm", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(display_frame, f"Action: {action}", 
                           (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                cv2.imshow('Robot View', display_frame)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                
        except KeyboardInterrupt:
            print("\nStopping robot...")
        finally:
            self.car.set_motor_model(0, 0, 0, 0)
            self.camera.stop()
            cv2.destroyAllWindows()
            print("Robot stopped successfully")

if __name__ == '__main__':
    controller = RobotController()
    controller.run()
