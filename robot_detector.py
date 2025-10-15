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
import motor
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
        """Run object detection on a frame"""
        # Preprocess image
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, self.input_shape)
        input_data = np.expand_dims(img_resized, axis=0)
        
        # Normalize if needed
        if self.input_details[0]['dtype'] == np.uint8:
            input_data = input_data.astype(np.uint8)
        else:
            input_data = (input_data.astype(np.float32) - 127.5) / 127.5
        
        # Run inference
        self.interpreter.set_tensor(self.input_details[0]['index'], input_data)
        self.interpreter.invoke()
        
        # Get results
        boxes = self.interpreter.get_tensor(self.output_details[0]['index'])[0]
        classes = self.interpreter.get_tensor(self.output_details[1]['index'])[0]
        scores = self.interpreter.get_tensor(self.output_details[2]['index'])[0]
        
        # Filter by confidence
        detections = []
        h, w = frame.shape[:2]
        
        for i in range(len(scores)):
            if scores[i] > confidence_threshold:
                class_id = int(classes[i])
                # Skip if class_id is out of range
                if class_id >= len(self.labels):
                    continue
                    
                ymin, xmin, ymax, xmax = boxes[i]
                detections.append({
                    'class': self.labels[class_id],
                    'score': float(scores[i]),
                    'bbox': [int(xmin * w), int(ymin * h), 
                            int(xmax * w), int(ymax * h)]
                })
        
        return detections


class RobotController:
    def __init__(self):
        """Initialize robot with detector and sensor"""
        self.detector = ObjectDetector()
        self.sensor = ultrasonic.Ultrasonic()
        
        # Initialize motor controller
        self.car = motor.Ordinary_Car()
        
        # Motor calibration for FORWARD movement
        # Adjust these if pulling left/right when going forward
        self.forward_mults = [1.0, 1.5, 1.0, 1.0]  # [FL, RL, FR, RR]
        
        # Motor calibration for STRAFING (from your calibration)
        self.strafe_mults = [1.05, 0.5, 1.05, 1.0]  # [FL, RL, FR, RR]
        
        # Track stuck state
        self.stopped_counter = 0
        self.max_stopped_time = 10  # frames to wait before reorienting
        
        # Track if robot is actually moving
        self.prev_distances = []  # Store recent distance readings
        self.stuck_threshold = 5   # If distance unchanged for this many frames, we're stuck
        self.distance_change_threshold = 3.0  # cm - minimum change to consider "moving"
        
        # Initialize camera
        self.camera = Picamera2()
        config = self.camera.create_preview_configuration(
            main={"size": (640, 480), "format": "RGB888"}
        )
        self.camera.configure(config)
        self.camera.start()
        time.sleep(2)  # Let camera warm up
    
    def analyze_scene(self):
        """Capture frame and analyze with both vision and distance"""
        # Get camera frame
        frame = self.camera.capture_array()
        
        # Detect objects
        detections = self.detector.detect(frame)
        
        # Get distance
        distance = self.sensor.get_distance()
        
        # Draw detections on frame
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            label = f"{det['class']}: {det['score']:.2f}"
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Display distance
        if distance:
            status = "STOP" if distance < SAFE_DISTANCE else "CAUTION" if distance < WARNING_DISTANCE else "CLEAR"
            color = (0, 0, 255) if distance < SAFE_DISTANCE else (0, 165, 255) if distance < WARNING_DISTANCE else (0, 255, 0)
            
            cv2.putText(frame, f"Distance: {distance}cm - {status}",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        return frame, detections, distance
    
    def set_motors_forward(self, base_speed):
        """Set motor speeds for forward movement with calibration"""
        speeds = [int(base_speed * m) for m in self.forward_mults]
        self.car.set_motor_model(speeds[0], speeds[1], speeds[2], speeds[3])
    
    def is_stuck(self, distance, action):
        """Detect if robot is stuck (not moving despite trying to)"""
        # Only check if robot is trying to move
        if action in ["STOP", "REORIENT"]:
            self.prev_distances = []  # Reset when intentionally stopped
            return False
        
        # If we have a valid distance reading, track it
        if distance:
            self.prev_distances.append(distance)
            
            # Keep only recent readings
            if len(self.prev_distances) > self.stuck_threshold:
                self.prev_distances.pop(0)
            
            # Check if we have enough readings to determine if stuck
            if len(self.prev_distances) >= self.stuck_threshold:
                # Calculate distance variation
                min_dist = min(self.prev_distances)
                max_dist = max(self.prev_distances)
                distance_change = max_dist - min_dist
                
                # If distance barely changed, we're stuck
                if distance_change < self.distance_change_threshold:
                    return True
        
        return False
    
    def decide_action(self, detections, distance):
        """Decide robot action based on detections and distance"""
        action = "CONTINUE"
        reason = ""
        
        # Check distance first (safety critical)
        if distance and distance < SAFE_DISTANCE:
            action = "STOP"
            reason = f"Too close: {distance}cm"
            self.stopped_counter += 1
        elif distance and distance < WARNING_DISTANCE:
            action = "SLOW"
            reason = f"Caution: {distance}cm"
            self.stopped_counter = 0
        else:
            self.stopped_counter = 0
        
        # If stopped for too long, trigger reorientation
        if self.stopped_counter >= self.max_stopped_time:
            action = "REORIENT"
            reason = "Stuck - reorienting"
            self.stopped_counter = 0
            return action, reason
        
        # Check for specific objects (only if not stopped)
        if action != "STOP":
            recognized_object = False
            for det in detections:
                if det['class'] == 'person' and det['score'] > 0.7:
                    if action == "CONTINUE":
                        action = "FOLLOW"
                        reason = f"Person detected: {det['score']:.2f}"
                    recognized_object = True
                elif det['class'] in ['cat', 'dog'] and det['score'] > 0.6:
                    action = "AVOID"
                    reason = f"Pet detected: {det['class']}"
                    recognized_object = True
            
            # If there are unrecognized objects detected, slow down
            if detections and not recognized_object and action == "CONTINUE":
                action = "SLOW"
                reason = f"Unknown object detected: {detections[0]['class']}"
        
        return action, reason
    
    def run(self, display=True, duration=None):
        """Main loop - run the robot controller"""
        print("Robot controller started. Press Ctrl+C to stop.")
        start_time = time.time()
        
        try:
            while True:
                # Check duration
                if duration and (time.time() - start_time) > duration:
                    break
                
                # Analyze scene
                frame, detections, distance = self.analyze_scene()
                
                # Decide action
                action, reason = self.decide_action(detections, distance)
                
                # Check if stuck (not moving despite trying)
                if self.is_stuck(distance, action):
                    action = "REORIENT"
                    reason = "Stuck - no movement detected"
                
                # Display action
                cv2.putText(frame, f"Action: {action}", (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                if reason:
                    cv2.putText(frame, reason, (10, 90),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                # Display frame
                if display:
                    cv2.imshow('Robot Vision', frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                
                # Print status
                distance_str = f"{distance}cm" if distance else "N/A"
                print(f"Action: {action:10} | Distance: {distance_str:>8} | Objects: {len(detections)}")
                
                # Motor control based on action
                if action == "STOP":
                    self.car.set_motor_model(0, 0, 0, 0)
                elif action == "REORIENT":
                    # Back up for 1 second
                    self.set_motors_forward(-600)
                    time.sleep(1.0)
                    # Turn right for 0.8 seconds (adjust timing as needed)
                    self.car.set_motor_model(600, 600, -600, -600)
                    time.sleep(0.8)
                    # Stop briefly
                    self.car.set_motor_model(0, 0, 0, 0)
                    time.sleep(0.2)
                elif action == "SLOW":
                    self.set_motors_forward(400)  # Very slow and cautious
                elif action == "FOLLOW":
                    self.set_motors_forward(800)  # Moderate forward when following person
                elif action == "AVOID":
                    self.set_motors_forward(-500)  # Slow backward
                elif action == "CONTINUE":
                    self.set_motors_forward(600)  # Slow forward when path is clear
                
                time.sleep(0.1)  # Small delay
        
        except KeyboardInterrupt:
            print("\nStopping robot...")
        
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Clean up resources"""
        self.car.close()  # Stop motors and cleanup PWM
        self.camera.stop()
        self.sensor.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    # Create and run robot controller
    robot = RobotController()
    robot.run(display=True)
