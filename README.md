# Autonomous Robot Navigation with Object Detection

An intelligent autonomous navigation system for a Raspberry Pi-powered mecanum wheel robot that uses computer vision and machine learning to detect, avoid, and navigate around obstacles in real-time.

## Demo

Watch the robot autonomously navigate through obstacles:

[![Robot Navigation Demo](https://img.youtube.com/vi/Ccv-WGFXWGw/0.jpg)](https://www.youtube.com/shorts/Ccv-WGFXWGw)

[View Demo on YouTube](https://www.youtube.com/shorts/Ccv-WGFXWGw)

## Features

### Intelligent Navigation Behaviors
- **Dynamic Obstacle Avoidance**: Smoothly veers around objects while maintaining forward momentum
- **Smart Strafing**: Uses mecanum wheels to strafe sideways around small obstacles (cones, bottles, plants)
- **Adaptive Reorientation**: Full backup-and-turn maneuver for large obstacles (furniture, walls)
- **Vision-Guided Decisions**: Scans left and right to choose the clearest path when stuck

### Advanced Detection System
- **Real-time Object Detection**: MobileNet SSD model detects 80+ object classes
- **Multi-Frame Tracking**: Confirms objects across multiple frames to eliminate false positives
- **Adaptive Confidence Thresholds**: Lower thresholds for small objects (cones, bottles) for better detection
- **Object Persistence Memory**: Remembers recently detected objects even when temporarily out of view

### Safety Features
- **Ultrasonic Distance Sensing**: Stops within 30cm of obstacles
- **Motion Detection**: Detects when robot is stuck (wheels spinning but not moving) and triggers recovery
- **Multi-Modal Sensor Fusion**: Combines camera vision with ultrasonic data for robust obstacle detection

### Special Behaviors
- **Person Following**: Tracks and follows detected persons
- **Pet Avoidance**: Backs away from detected cats and dogs
- **Size-Based Logic**: Treats small objects differently than large furniture/walls

## Hardware Requirements

- **Raspberry Pi 4** (4GB+ RAM recommended)
- **Raspberry Pi Camera Module** (OV5647 or compatible)
- **Ultrasonic Distance Sensor** (HC-SR04 or compatible)
- **Freenove 4WD Smart Car Kit** with mecanum wheels
- **PCA9685 PWM Motor Driver**
- **Servo Motor** for camera pan/tilt

## Software Dependencies

### System Requirements
```bash
sudo apt-get update
sudo apt-get install python3-picamera2 python3-venv i2c-tools
```

### Enable I2C
The motor and servo board needs I2C, which is off on a fresh Raspberry Pi OS install:
```bash
sudo raspi-config nonint do_i2c 0   # 0 means "on"
sudo reboot
```
After the reboot, turn on the car and run `i2cdetect -y 1`. Address `40` (the motor and servo board) should be listed.

### Python Packages
These are installed from `requirements.txt` in the installation steps below. The project uses `ai-edge-litert`, the successor to `tflite-runtime`, which has no build for Python 3.13.

### Freenove 4WD Kit Code
```bash
cd ~
git clone https://github.com/Freenove/Freenove_4WD_Smart_Car_Kit_for_Raspberry_Pi.git
```

## Installation

1. **Clone this repository**
```bash
git clone https://github.com/sibleyv/robot-vision-navigation.git
cd robot-vision-navigation
```

2. **Set up virtual environment**
```bash
python3 -m venv venv --system-site-packages
source venv/bin/activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Download the ML model**
```bash
wget https://storage.googleapis.com/download.tensorflow.org/models/tflite/coco_ssd_mobilenet_v1_1.0_quant_2018_06_29.zip
unzip coco_ssd_mobilenet_v1_1.0_quant_2018_06_29.zip
mv detect.tflite ssd_mobilenet_v3.tflite
```

The COCO labels file (`coco_labels.txt`) is already included. Don't swap it for an 80-name COCO list: this model's IDs follow the longer original list, so objects would get the wrong names.

## Usage

### Before You Start

- Turn on **both** switches on the car board: the **Power Switch (S1)** and the **Load Switch (S2)**. With the Load Switch off, the distance sensor and camera servo don't work.
- For a first run, prop the robot up with its wheels off the ground. It starts driving on its own.
- Run it from the Pi's desktop (monitor or VNC), because it opens a video window.
- On the floor, use an open area away from stairs. The robot can't detect drop-offs, and it follows people.

### Running the Robot

```bash
source venv/bin/activate
python3 robot_detector.py
```

The robot will:
1. Initialize camera and sensors
2. Begin autonomous exploration
3. Detect and navigate around obstacles
4. Follow persons and avoid pets
5. Automatically recover when stuck

Press `Ctrl+C` or `q` to stop.

### Calibration (Optional)

If your robot drifts when moving forward:

1. **Adjust wheel multipliers** in `robot_detector.py`:
```python
# Forward movement calibration
self.forward_mults = [1.0, 1.5, 1.0, 1.0]  # [FL, RL, FR, RR]

# Strafing calibration  
self.strafe_mults = [1.05, 0.5, 1.05, 1.0]  # [FL, RL, FR, RR]
```

2. **Test and adjust**: Run the robot and tweak values until it moves straight

## How It Works

### Navigation Decision Logic

The robot uses a hierarchical decision system:

```
1. STOPPED (< 30cm from obstacle)
   ├─ Large object (furniture/wall) → Wait → Full REORIENT
   └─ Small object (cone/bottle) → Wait 2 frames → NAVIGATE_AROUND (strafe)

2. STUCK (wheels spinning, no motion detected)
   └─ Wait 20 frames → Force REORIENT

3. OBJECT IN PATH (obstacle ahead while moving)
   ├─ Close (< 50cm) → VEER sharply
   └─ Far (> 50cm) → VEER gently

4. SPECIAL CASES
   ├─ Person detected → FOLLOW at high speed
   └─ Cat/Dog detected → AVOID (backup)

5. CLEAR PATH
   └─ CONTINUE forward
```

### Object Classification

- **Large Objects** (require full reorientation): couch, chair, dining table, bed, toilet, refrigerator, tv, person, car, bicycle, etc.
- **Small Objects** (can navigate around): bottle, cup, vase, cone, toy, book, potted plant, sports ball, etc.
- **Unknown Objects**: Default to small (navigate around)

### Navigation Maneuvers

**VEER (Dynamic Avoidance)**
- Slows one side while maintaining forward speed
- Obstacle on left → slow left wheels 50%, keep right at 100%
- Smooth curves around obstacles

**NAVIGATE_AROUND (Strafing)**
1. Back up 0.6 seconds
2. Scan left and right (vision-guided)
3. Strafe sideways 0.8 seconds toward clearer side
4. Move forward 0.6 seconds
5. Continue exploring

**REORIENT (Full Recovery)**
1. Back up 0.8 seconds
2. Scan left and right
3. Turn 90° toward clearer side
4. Continue exploring

## Performance

- **Detection Rate**: about 7-8 FPS on Raspberry Pi 4 (measured with detection and distance sensing)
- **Obstacle Detection Range**: 30-300cm (ultrasonic + vision)
- **Object Classes**: 80+ (COCO dataset)
- **False Positive Reduction**: Multi-frame tracking requires 2+ consecutive detections
- **Recovery Time**: ~3-5 seconds for navigation around obstacles

## Customization

### Adjusting Detection Sensitivity

Edit confidence thresholds in `robot_detector.py`:

```python
# Lower = more sensitive (more false positives)
# Higher = less sensitive (miss some objects)
threshold = 0.35 if is_small else 0.5
```

### Changing Navigation Speeds

```python
"FOLLOW": 800,      # Following person
"CONTINUE": 600,    # Normal cruising
"VEER": 350-450,    # Avoiding obstacles
"AVOID": -400       # Backing from pets
```

### Adding Custom Behaviors

Add new object classes to trigger custom actions:

```python
if 'cup' in obj_class:
    return "CUSTOM_ACTION", speed, obj_class, position
```

## Troubleshooting

**Robot drives backward when it should go forward**
- Flip `MOTOR_DIRECTION` in `robot_motors.py` between `-1` and `1`

**Program freezes at startup, or the camera doesn't turn**
- Make sure the Load Switch (S2) is on
- Check the distance sensor wiring: VCC-5V, Trig-TRIG, Echo-ECHO, Gnd-GND

**"No such file or directory" for `/dev/i2c-1`**
- Enable I2C (see Software Dependencies) and reboot

**"Camera frontend has timed out"**
- Shut down the Pi and reseat the camera ribbon cable at both ends

**Robot veers to one side**
- Adjust `forward_mults` calibration values
- Increase multiplier for slower wheel

**Not detecting small objects**
- Lower confidence threshold for specific objects
- Ensure good lighting conditions
- Check camera focus

**Getting stuck in loops**
- Adjust motion detection threshold
- Increase `max_stuck_time` patience
- Check wheel traction on surface

**Never triggers strafing**
- Check debug output: `[DEBUG] Stopped. Object: ...`
- Verify objects aren't classified as "large"
- Ensure ultrasonic sensor reading < 30cm

## Project Structure

```
robot-vision-navigation/
├── robot_detector.py          # Main navigation system
├── robot_motors.py            # Motor direction setting
├── ssd_mobilenet_v3.tflite   # Object detection model
├── coco_labels.txt            # Object class labels
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## Contributing

Contributions are welcome! Areas for improvement:

- [ ] Add path planning for goal-based navigation
- [ ] Implement SLAM for mapping
- [ ] Add obstacle memory/avoidance history
- [ ] Improve small object detection reliability
- [ ] Add remote control override
- [ ] Create web dashboard for monitoring

## License

This project is open source and available under the MIT License.

## Acknowledgments

- **Freenove** for the 4WD Smart Car Kit and motor control libraries
- **TensorFlow** for the MobileNet SSD model
- **COCO Dataset** for object detection training data
- **Anthropic's Claude** for development assistance

---
