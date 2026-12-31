# Autonomous Robot Navigation with Object Detection

A Raspberry Pi 4 robot car that follows a person, explores rooms on its own, and avoids obstacles, using a camera and an ultrasonic distance sensor. You control it from a phone, and everything runs on the Pi, with no cloud service.

It has three modes:

- **Follow me**: follows a person, goes around things in the way, and searches for them if it loses them
- **Explore**: wanders around by itself, avoiding furniture, walls, people and pets
- **Drive it**: you drive it with buttons while watching its camera

## Demo

Watch the robot navigate through obstacles on its own:

[![Robot Navigation Demo](https://img.youtube.com/vi/Ccv-WGFXWGw/0.jpg)](https://www.youtube.com/shorts/Ccv-WGFXWGw)

[View Demo on YouTube](https://www.youtube.com/shorts/Ccv-WGFXWGw)

## Features

### Following a Person
- Steers toward the person and stops about 45cm away
- Sidesteps things on the floor, then carries on following
- When it loses someone, drives to where it last saw them, looks for the opening if a wall is in the way, then searches from there
- Moves on if the "person" never moves, since furniture sometimes looks like one

### Avoiding Obstacles
- **Object detection**: a MobileNet SSD model recognizes 80 kinds of everyday objects
- **Floor check**: spots things on the floor by their texture and color, even if the model doesn't recognize them (tested with dog toys on a wood floor)
- **Reflection check**: ignores most bright patches of light on the floor, when the distance sensor sees past them
- **Different moves for different objects**: curves around things early, sidesteps small ones using the mecanum wheels, and backs up and turns away from furniture and walls
- **Looking around**: turns the camera and distance sensor left and right to find the most open way
- **Pets**: backs away from cats and dogs

### Phone Dashboard
- Live video, mode buttons, manual driving and a STOP button, protected by a PIN
- Shows the latest drives, with a spreadsheet file to download

### Safety
- Stops when something is within 30cm ahead
- Stops the wheels if the program hangs for 0.7 seconds
- Won't start without a distance reading, and stops if the readings drop out
- Notices when it's stuck and backs out

### Known Limits
- It can't detect stairs or other drop-offs
- There is no rear sensor, so it backs up only briefly and without looking
- It doesn't build a map or remember rooms
- Rugs, narrow reflections and door frames can cause unnecessary sidesteps
- Furniture and posters are sometimes mistaken for people

## Hardware Requirements

- **Raspberry Pi 4** (4GB+ RAM recommended)
- **Freenove 4WD Smart Car Kit** with mecanum wheels. The code uses these parts of the car:
  - Camera (OV5647)
  - Ultrasonic distance sensor (HC-SR04)
  - PCA9685 motor and servo board
  - Two servos that turn and tilt the camera and distance sensor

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
The path to this code is written into `robot_detector.py`, `robot_motors.py` and `mecanum_calibration.py` as `/home/vince/...`. Change it to your own home folder in all three.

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
The model is MobileNet SSD **v1**. The code expects the `v3` file name.

The COCO labels file (`coco_labels.txt`) is already included. Don't swap it for an 80-name COCO list: this model's IDs follow the longer original list, so objects would get the wrong names.

## Usage

### Before You Start

- Turn on **both** switches on the car board: the **Power Switch (S1)** and the **Load Switch (S2)**. With the Load Switch off, the distance sensor and camera servo don't work.
- For a first run, prop the robot up with its wheels off the ground.
- On the floor, use an open area away from stairs. The robot can't detect drop-offs, and it follows people.

### Running with the Phone Dashboard

This is the main way to use the robot. It works over SSH, without a monitor on the Pi:

```bash
source venv/bin/activate
python3 robot_detector.py --dashboard
```

Open the address it prints on a phone or laptop on the same Wi-Fi and enter the PIN. The robot stays still until you tap **Follow me**, **Explore** or **Drive it**.

- **STOP** works even if the rest of the program is busy or frozen, as long as the phone is connected
- In **Drive it**, the robot stops if you let go or the phone loses its connection. In **Follow me** and **Explore**, it keeps going without the phone
- In **Drive it**, driving forward is blocked within 30cm of an obstacle. Sideways and backward aren't checked
- The PIN is saved in `~/.config/robot-dashboard/pin`. Delete that file to get a new one
- The connection isn't encrypted. Use it only on your home network, and never forward its port to the internet

Press `Ctrl+C` in the terminal to quit.

### Running without the Dashboard

Run this from the Pi's desktop (monitor or VNC), because it opens a video window. **The robot starts driving right away**, following people and exploring when it doesn't see any:

```bash
source venv/bin/activate
python3 robot_detector.py
```

Press `Ctrl+C` or `q` to stop.

### Drive Log

Drives are saved in `~/robot-logs` as CSV files, which open in Excel or Google Sheets:

- `drives.csv`: one line per drive (time, sidesteps, how often it got stuck, lost and found you). The dashboard shows the latest under **Last drives** and can download the file
- `details-*.csv`: every decision. The oldest are deleted when they reach 20 MB in total

Pictures of the things on the floor it moved away from are kept in the `avoided` folder there (latest 200), to check for false alarms.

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

- **Speed**: about 10 camera frames per second on a Raspberry Pi 4 while following a person, with the video window open
- **Following**: in the latest test, a drive of about 3.5 minutes through an apartment, it lost the person 8 times and found them again all 8 times
- **Fewer false alarms**: an object must appear in 3 of the last 5 frames to count

## Customization

### Adjusting Detection Sensitivity

Edit confidence thresholds in `robot_detector.py`:

```python
# Lower = more sensitive (more false positives)
# Higher = less sensitive (miss some objects)
threshold = 0.35 if is_small else confidence_threshold  # 0.5 by default
```

People have their own setting, `PERSON_CONFIDENCE`, at the top of the file.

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
- Orange boxes in the video show what the floor check sees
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
├── mecanum_calibration.py     # Tests wheel speeds for straight sidesteps
├── ssd_mobilenet_v3.tflite    # Object detection model (you download this)
├── coco_labels.txt            # Object class labels
├── requirements.txt           # Python dependencies
├── LICENSE                    # MIT License
└── README.md                  # This file
```

## Contributing

Contributions are welcome! Areas for improvement:

- [ ] Add path planning for goal-based navigation
- [ ] Implement SLAM for mapping
- [ ] Add obstacle memory/avoidance history
- [ ] Improve small object detection reliability
- [ ] Handle rugs and narrow reflections better

## License

This project is open source and available under the MIT License.

## Acknowledgments

- **Freenove** for the 4WD Smart Car Kit and motor control libraries
- **TensorFlow** for the MobileNet SSD model
- **COCO Dataset** for object detection training data
- **Anthropic's Claude** for development assistance
