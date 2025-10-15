# Autonomous Robot Navigation with Computer Vision

An intelligent navigation system for a 4-wheel mecanum drive robot that combines real-time object detection using TensorFlow Lite with ultrasonic distance sensing for autonomous exploration and obstacle avoidance.

## Features

- **Real-time Object Detection**: Uses MobileNet SSD to detect 80+ object classes
- **Multi-modal Sensor Fusion**: Combines camera vision with ultrasonic distance sensing
- **Adaptive Behavior System**: 
  - Follow detected persons
  - Avoid pets (cats/dogs)
  - Slow down for unknown objects
  - Automatic reorientation when stuck
- **Mecanum Wheel Support**: Individual wheel calibration for precise movement
- **Autonomous Navigation**: Self-correcting pathfinding with obstacle avoidance

## Hardware Requirements

- Raspberry Pi 4 (4GB+ recommended)
- Raspberry Pi Camera Module (OV5647 or similar)
- Ultrasonic Distance Sensor (HC-SR04 or similar)
- Freenove 4WD Smart Car Kit (or compatible mecanum wheel robot)
- PCA9685 PWM Motor Driver

## Software Dependencies

### System Requirements
- Raspberry Pi OS (64-bit recommended)
- Python 3.9+

### Python Packages
```bash
pip install tflite-runtime opencv-python numpy picamera2
```

### Freenove 4WD Kit Code
This project requires the Freenove motor control modules:

```bash
cd ~
git clone https://github.com/Freenove/Freenove_4WD_Smart_Car_Kit_for_Raspberry_Pi.git
```

If you install it in a different location, update the path in `robot_detector.py` (line 13).

## Installation

### 1. Clone this repository
```bash
cd ~
git clone https://github.com/sibleyv/robot-vision-navigation.git
cd robot-vision-navigation
```

### 2. Set up Python virtual environment
```bash
python3 -m venv venv --system-site-packages
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Download ML model
```bash
wget https://storage.googleapis.com/download.tensorflow.org/models/tflite/coco_ssd_mobilenet_v1_1.0_quant_2018_06_29.zip
unzip coco_ssd_mobilenet_v1_1.0_quant_2018_06_29.zip
mv detect.tflite ssd_mobilenet_v3.tflite
```

### 5. Create labels file
The `coco_labels.txt` file is included in this repository with all 80 COCO object classes.

## Usage

### First Time Setup: Calibrate Your Robot

Mecanum wheels require calibration for straight movement:

```bash
python3 mecanum_calibration.py
```

This interactive tool allows you to:
- Test forward movement and strafing
- Adjust individual wheel multipliers in real-time
- Fine-tune until the robot moves straight and strafes cleanly

Follow the on-screen prompts:
- Press `r` to strafe right, `l` to strafe left, `f` to move forward
- Press `1`, `2`, `3`, or `4` to adjust individual wheel speeds
- Press `s` to save your calibrated values
- Update `robot_detector.py` with your final multiplier values

### Run the Navigation System

```bash
source venv/bin/activate
python3 robot_detector.py
```

The robot will:
1. Initialize camera and sensors
2. Begin autonomous exploration
3. Detect and respond to objects
4. Avoid obstacles and reorient when stuck

Press `Ctrl+C` or `q` to stop.

## Configuration

Edit `robot_detector.py` to adjust:

```python
# Distance thresholds (cm)
SAFE_DISTANCE = 30      # Stop distance
WARNING_DISTANCE = 50   # Slow down distance

# Motor speeds (0-2000)
# Configured in motor control section:
# SLOW: 400, CONTINUE: 600, FOLLOW: 800

# Wheel calibration multipliers (adjust after running mecanum_calibration.py)
self.forward_mults = [1.0, 1.5, 1.0, 1.0]  # [FL, RL, FR, RR]
self.strafe_mults = [1.05, 0.5, 1.05, 1.0]  # [FL, RL, FR, RR]
```

## Architecture

### System Overview
```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│   Camera    │────▶│   Object     │────▶│  Decision   │
│  (picamera) │     │  Detection   │     │   Engine    │
└─────────────┘     │ (TFLite SSD) │     └─────────────┘
                    └──────────────┘            │
┌─────────────┐                                 │
│ Ultrasonic  │─────────────────────────────────┤
│   Sensor    │                                 ▼
└─────────────┘                         ┌──────────────┐
                                        │Motor Control │
                                        │  (PCA9685)   │
                                        └──────────────┘
```

### Key Components

**ObjectDetector**: Runs TensorFlow Lite inference on camera frames
- Pre-trained MobileNet SSD model
- 80 COCO object classes
- Confidence threshold filtering

**RobotController**: Main control loop integrating all sensors
- Sensor fusion logic
- Behavior state machine
- Motor control with calibration
- Stuck detection via distance monitoring

**Behavior States**:
- `STOP`: Obstacle too close (<30cm)
- `SLOW`: Caution zone or unknown object detected
- `FOLLOW`: Person detected, follow at moderate speed
- `AVOID`: Pet detected, back away
- `CONTINUE`: Clear path, normal forward movement
- `REORIENT`: Stuck detection triggered, back up and turn

## Troubleshooting

### Robot pulls to one side
Run `mecanum_calibration.py` and adjust wheel multipliers. Mecanum wheels are very sensitive to speed differences between wheels.

**Common calibration needs:**
- If pulling left when moving forward: increase right side multipliers or decrease left side
- If drifting during strafing: adjust front vs. rear wheel balance
- Start with small adjustments (0.05 increments)

### Object detection not working
- Verify model file: `ssd_mobilenet_v3.tflite` exists in project directory
- Check labels file has 80 entries
- Ensure adequate lighting for camera
- Check camera connection: `libcamera-hello` to test

### Ultrasonic sensor returns None or inconsistent readings
- Check wiring: GPIO 27 (TRIG), GPIO 22 (ECHO)
- Verify 5V power and ground connections
- Some sensors need voltage divider on ECHO pin (5V→3.3V)
- Test with Freenove's test.py: `python test.py Ultrasonic`

### Camera not detected
```bash
sudo raspi-config
# Interface Options → Camera → Enable
# Reboot after enabling
```

### Robot gets stuck frequently
- Adjust `SAFE_DISTANCE` (increase to stop earlier)
- Lower motor speeds for more reaction time
- Check that ultrasonic sensor is mounted at appropriate height
- Ensure camera has unobstructed view

### Virtual environment issues
If you get "externally-managed-environment" errors, use the `--system-site-packages` flag when creating venv, or install system-wide packages via apt.

## Performance Notes

- **FPS**: ~5-10 fps with object detection (Raspberry Pi 4)
- **Detection Range**: ~30-200cm (ultrasonic sensor dependent)
- **Object Detection Latency**: ~100-200ms per frame
- **Best Surface**: Smooth, flat floors (mecanum wheels perform poorly on carpet)
- **Battery Life**: Varies with usage; monitoring not yet implemented

## Future Enhancements

- [ ] Voice control integration
- [ ] Multiple object tracking
- [ ] Path planning algorithms (A*, RRT)
- [ ] Data logging and visualization

## License

MIT License - see LICENSE file for details

## Acknowledgments

- **Freenove** for the 4WD Smart Car Kit and motor control code
- **TensorFlow team** for TensorFlow Lite and pre-trained models
- **Raspberry Pi Foundation** for picamera2 library and excellent hardware
- Inspired by autonomous robotics research and the maker community

## Author

Vincent Sibley  
https://github.com/sibleyv

---

**Project Status**: Active Development  
**Last Updated**: 10/14/2025
