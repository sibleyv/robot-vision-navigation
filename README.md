# Autonomous Robot Navigation with Object Detection

An intelligent autonomous navigation system for a Raspberry Pi-powered mecanum wheel robot that uses computer vision and machine learning to detect, avoid, and navigate around obstacles in real-time.

## Demo

Watch the robot autonomously navigate through obstacles:

[![Robot Navigation Demo](https://img.youtube.com/vi/Ccv-WGFXWGw/0.jpg)](https://www.youtube.com/shorts/Ccv-WGFXWGw)

[View Demo on YouTube](https://www.youtube.com/shorts/Ccv-WGFXWGw)

## Features

### Intelligent Navigation Behaviors
- **Dynamic Obstacle Avoidance**: Smoothly veers around objects while maintaining forward momentum
- **Smart Strafing**: Uses mecanum wheels to sidestep small obstacles and drive past them, including while following a person
- **Adaptive Reorientation**: Full backup-and-turn maneuver for large obstacles (furniture, walls)
- **Vision-Guided Decisions**: Scans left and right to choose the clearest path when stuck

### Advanced Detection System
- **Floor Check**: Spots things on the floor by their texture and color, even if the model doesn't recognize them (tested with dog toys on a wood floor)
- **Reflection Check**: Ignores bright patches of light on the floor when the distance sensor sees past them
- **Real-time Object Detection**: MobileNet SSD model detects 80+ object classes
- **Multi-Frame Tracking**: Confirms objects across multiple frames to eliminate false positives
- **Adaptive Confidence Thresholds**: Lower thresholds for small objects (bottles, cups) for better detection
- **Object Persistence Memory**: Remembers recently detected objects for 2 seconds after they leave the view

### Safety Features
- **Ultrasonic Distance Sensing**: Stops within 30cm of obstacles
- **Motor Watchdog**: Stops the wheels if the program hangs for 0.7 seconds
- **Sensor Check**: Won't start without a distance reading, and stops if readings drop out
- **Motion Detection**: Detects when robot is stuck (wheels spinning but not moving) and triggers recovery
- **Multi-Modal Sensor Fusion**: Combines camera vision with ultrasonic data for robust obstacle detection

### Special Behaviors
- **Person Following**: Steers toward a person and holds about 45cm away
- **Following Around Corners**: Drives to where it last saw the person, looks for the opening if a wall is in the way, then searches from there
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

### Phone Dashboard

Live video, a stop button, and manual driving from a phone on the same Wi-Fi. It doesn't need the Pi's desktop, so it also works over SSH:

```bash
source venv/bin/activate
python3 robot_detector.py --dashboard
```

Open the address it prints on your phone and enter the PIN. The robot stays still until you tap a mode:

- **Follow me**: follows a person. If it loses them, it looks around, then drives around until it finds them
- **Explore**: wanders around and avoids people instead of following them
- **Drive it**: you drive it with the buttons

- **STOP** works even if the rest of the program is busy or frozen, as long as the phone is connected
- When driving, the robot stops if you let go or the phone loses its connection. In **Follow me** and **Explore**, it keeps going without the phone
- Driving forward is blocked within 30cm of an obstacle. Sideways and backward aren't checked
- The PIN is saved in `~/.config/robot-dashboard/pin`. Delete that file to get a new one

### Drive Log

Drives are saved in `~/robot-logs` as CSV files, which open in Excel or Google Sheets:

- `drives.csv`: one line per drive (time, sidesteps, how often it got stuck, lost and found you). The dashboard shows the latest under **Last drives** and can download the file
- `details-*.csv`: every decision. The oldest are deleted when they reach 20 MB in total

Pictures of the things on the floor it moved away from are kept in the `avoided` folder there (latest 200), to check for false alarms.
- The connection isn't encrypted. Use it only on your home network, and never forward its port to the internet

### Calibration (Optional)

If your robot drifts when moving forward:

1. **Adjust wheel multipliers** in `robot_detector.py`:
```python
# Forward movement calibration
self.forward_mults = [1.13, 1.08, 0.97, 0.87]  # [FL, RL, FR, RR]

# Strafing calibration  
self.strafe_mults = [1.05, 0.5, 1.05, 1.0]  # [FL, RL, FR, RR]
```

2. **Test and adjust**: Run the robot and tweak values until it moves straight

## How It Works

### Navigation Decision Logic

The robot uses a hierarchical decision system:

```
1. NO DISTANCE READING
   └─ STOP until the sensor answers

2. STUCK (driving, but the distance or the view isn't changing)
   └─ Wait 2.6 seconds → REORIENT

3. SOMETHING ON THE FLOOR IN THE WAY (< 60cm, recognized or not)
   ├─ Following someone → Check that side for room, SIDESTEP, then PASS straight by it
   │  (if only the distance sensor sees it, stop for 0.5 seconds and check again first)
   └─ Exploring → Turn away in small steps, or SURVEY (see 6) after 4 of them

4. PERSON
   ├─ In view, farther than 45cm → FOLLOW, steering toward them
   ├─ In view, closer than 45cm → Hold still, turning in small steps to face them
   ├─ Hasn't moved at all for 12 seconds → Probably furniture: SURVEY and move on
   ├─ Might be a person → LOOK (hold still) for up to 1.5 seconds
   ├─ Lost from more than 90cm away → CHASE: drive to where they were last seen
   │  (blocked by a wall → OPENING: look for a way around it), then search there
   └─ Lost up close → Wait 2 seconds, then turn and look around, then explore to find them

5. STOPPED (< 30cm from something)
   ├─ Small object → Wait 0.4 seconds → NAVIGATE_AROUND (strafe)
   ├─ Large or unknown object → Wait 1 second → REORIENT
   └─ Person seen a moment ago → Wait 3 seconds → REORIENT

6. SOMETHING AHEAD (< 65cm, even if the camera sees nothing)
   └─ LOOK first, then SURVEY: look around with the distance sensor and turn
      toward the most room, or turn around if there isn't any
      (small objects are left for NAVIGATE_AROUND)

7. OBSTACLE IN PATH AND NEARBY (about 1m or less)
   └─ VEER around it

8. CAT OR DOG IN VIEW
   └─ AVOID (back away)

9. SOMETHING BESIDE THE PATH (seen by looking left and right while exploring)
   ├─ Much more room on one side, and something coming up ahead → VEER that way
   ├─ Closer than 45cm on one side → VEER away
   ├─ Closer than 25cm on one side → TURN away
   └─ Closer than 25cm on both sides → REORIENT

10. CLEAR PATH
   └─ Look both ways after starting or turning, then CONTINUE forward
```

### Object Classification

- **Large Objects** (require full reorientation): couch, chair, dining table, bed, toilet, refrigerator, tv, person, car, bicycle, etc.
- **Small Objects** (can navigate around): bottle, cup, vase, book, potted plant, sports ball, etc.
- **Unknown Objects**: Treated like a wall (full reorientation)

### Navigation Maneuvers

**VEER (Dynamic Avoidance)**
- Drives a curve toward the side with more room
- Obstacle on left → slow right wheels to turn right, away from it
- Smooth curves around obstacles

**NAVIGATE_AROUND (Strafing)**
1. Back up 0.6 seconds
2. Scan left and right (vision-guided)
3. Strafe sideways 0.8 seconds toward clearer side, with the sensor facing that way (turns away instead if blocked)
4. Move forward 0.6 seconds, stopping early if something is within 30cm
5. Continue exploring

**SURVEY (Finding Open Space)**
1. Measure the distance in 5 directions, from 45° left to 45° right
2. Turn toward the direction with the most room
   in small steps, stopping when the open space is really ahead
3. Turn around instead if nothing has 70cm of room
4. If it has hardly driven since the last SURVEY, turn in a full circle and take the best way out

**REORIENT (Full Recovery)**
1. Back up 0.5 seconds (there is no rear sensor)
2. SURVEY, then continue exploring

## Performance

- **Detection Rate**: about 10 FPS on Raspberry Pi 4 while following a person, with the video window open
- **Obstacle Detection Range**: 30-300cm (ultrasonic + vision)
- **Object Classes**: 80+ (COCO dataset)
- **False Positive Reduction**: Multi-frame tracking requires 3 of the last 5 frames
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

Speeds, distances and wait times are constants at the top of `robot_detector.py`. 

### Adding Custom Behaviors

Add new object classes to trigger custom actions:

```python
if 'cup' in obj_class:
    return "CUSTOM_ACTION", speed, obj_class, position
```

## Troubleshooting

**Sidesteps when nothing is there, or misses things on the floor**
- Orange boxes in the video window show what the floor check sees
- Raise `MIN_TEXTURE` in `floor_check.py` for false alarms, lower it for misses
- Smooth objects close to the floor's color are hard for it to see

**Robot drives backward when it should go forward**
- Flip `MOTOR_DIRECTION` in `robot_motors.py` between `-1` and `1`

**"No reading from the distance sensor", or the camera doesn't turn**
- Make sure the Load Switch (S2) is on
- Check the distance sensor wiring: VCC-5V, Trig-TRIG, Echo-ECHO, Gnd-GND

**"No such file or directory" for `/dev/i2c-1`**
- Enable I2C (see Software Dependencies) and reboot

**"Camera frontend has timed out"**
- Shut down the Pi and reseat the camera ribbon cable at both ends

**Distance reads about 60cm all the time**
- The camera head is tilted down and the sensor sees the floor. Raise `HEAD_TILT`

**Wheels hum or stall when turning**
- Run `wheel_test.py`, then set `MIN_WHEEL_SPEED` above the highest result. If it stalls while rolling slowly, raise `MIN_ROLL_SPEED`

**Robot veers to one side**
- Adjust `forward_mults` calibration values
- Increase multiplier for slower wheel

**Not detecting small objects**
- Lower confidence threshold for specific objects
- Ensure good lighting conditions
- Check camera focus

**Getting stuck in loops**
- Adjust motion detection threshold
- Increase `STUCK_TIME`
- Check wheel traction on surface

**Never triggers strafing**
- Check the log for the object name on the `STOP` line
- Verify objects aren't classified as "large"
- Ensure ultrasonic sensor reading < 30cm

## Project Structure

```
robot-vision-navigation/
├── robot_detector.py          # Main navigation system
├── dashboard.py               # Phone dashboard: web server
├── dashboard.html             # Phone dashboard: page
├── robot_motors.py            # Motor direction setting and watchdog
├── distance_sensor.py         # Distance sensor with dropout detection
├── drive_log.py               # Saves drives as CSV files
├── floor_check.py             # Finds unrecognized things on the floor
├── head_sweep.py              # Looks left and right while exploring
├── wheel_test.py              # Finds the lowest power that turns each wheel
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

## License

This project is open source and available under the MIT License.

## Acknowledgments

- **Freenove** for the 4WD Smart Car Kit and motor control libraries
- **TensorFlow** for the MobileNet SSD model
- **COCO Dataset** for object detection training data
- **Anthropic's Claude** for development assistance

---
