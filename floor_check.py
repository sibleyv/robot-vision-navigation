"""
Find things on the floor without needing to know what they are.

The floor right in front of the robot is smooth and evenly colored. Anything
that is much bumpier or a clearly different color is treated as an object. Its
distance comes from where it touches the floor in the picture, so this only
works at the camera tilt it was measured at (HEAD_TILT 90 in robot_detector.py).
"""

import cv2
import numpy as np

WIDTH, HEIGHT = 320, 240
SKIP = 120              # Rows above the floor that don't need checking

# Where the floor is in the picture, measured with a toy at 1, 2 and 3 feet:
# row (0 = top, 1 = bottom) = HORIZON + ROW_CM / distance in cm
HORIZON = 0.527
ROW_CM = 14.8
FOCAL = 0.95            # Focal length / picture width, for sideways distances

MAX_DISTANCE = 90       # Ignore things farther away than this (cm)
MIN_TEXTURE = 2.5       # Wood floor measures about 0.6, reflections 2 to 3
CORE_TEXTURE = 4.0      # A real object has some part at least this bumpy
SOLID_TEXTURE = 3.5     # Reflections below an object measure up to 3.3, objects more
TEXTURE_RATIO = 3.0     # On bumpier floors, this many times the floor's texture
COLOR_DIFFERENCE = 24
BRIGHTNESS = 105        # Texture is measured as if the floor were this bright
MIN_WIDTH_CM = 2.5
# Light shining on the floor is brighter than the floor and has no dark parts. Real
# things have shadows and gaps: their darkest tenth measured under 0.6 of the floor
LIGHT_DARKEST = 0.85
LIGHT_BRIGHTEST = 1.15
WIDE = 0.75             # Wider than this part of the picture: wall, rug, couch


class FloorCheck:
    def __init__(self):
        self.floor_texture = 0.6
        self.brightness = BRIGHTNESS
        self.floor_color = None

    @staticmethod
    def bumpiness(light):
        """Detail that runs in more than one direction.

        Wood grain and reflections run mostly one way, so they score low.
        """
        light = cv2.GaussianBlur(light, (0, 0), 1.0)
        dx = cv2.Sobel(light, cv2.CV_32F, 1, 0) / 8
        dy = cv2.Sobel(light, cv2.CV_32F, 0, 1) / 8
        xx, yy, xy = (cv2.blur(a, (13, 13)) for a in (dx * dx, dy * dy, dx * dy))
        weakest = (xx + yy) / 2 - np.sqrt(((xx - yy) / 2) ** 2 + xy * xy)
        return np.sqrt(np.maximum(0, weakest))

    def find(self, frame):
        """Return objects on the floor, nearest first.

        Each is a dict with distance, left and right in cm. Left and right are
        measured from the robot's center line, negative = left.
        """
        small = cv2.resize(frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(small[SKIP:], cv2.COLOR_BGR2LAB).astype(np.float32)
        texture = self.bumpiness(lab[..., 0])

        near = (slice(int(HEIGHT * 0.86) - SKIP, int(HEIGHT * 0.98) - SKIP),
                slice(int(WIDTH * 0.2), int(WIDTH * 0.8)))
        brightness = float(np.median(lab[..., 0][near]))
        self.brightness += 0.2 * (brightness - self.brightness)
        texture *= BRIGHTNESS / max(30.0, self.brightness)
        color = cv2.blur(lab[..., 1:], (7, 7))
        near_texture = float(np.median(texture[near]))
        near_color = np.median(color[near].reshape(-1, 2), axis=0)
        if self.floor_color is None:
            self.floor_color = near_color

        scale = max(1.0, TEXTURE_RATIO * self.floor_texture / MIN_TEXTURE)
        bumpy = texture > MIN_TEXTURE * scale
        colored = np.abs(color - self.floor_color).max(axis=2) > COLOR_DIFFERENCE
        mask = (bumpy | colored).astype(np.uint8)
        top = int(HEIGHT * 0.6) - SKIP
        mask[:top] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

        objects = []
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        for i in range(1, count):
            x, y, w, h, area = stats[i]
            # A shiny floor shows a faint reflection below things, which would
            # make them look closer. End the object where it stops being solid.
            part = labels[y:y + h, x:x + w] == i
            solid = (texture[y:y + h, x:x + w] > SOLID_TEXTURE * scale) | colored[y:y + h, x:x + w]
            solid_rows = np.flatnonzero((solid & part).sum(axis=1) >= max(2, 0.05 * w))
            if len(solid_rows) == 0:
                continue
            h = int(solid_rows[-1]) + 1
            bottom = (y + h + SKIP) / HEIGHT
            distance = ROW_CM / max(0.01, bottom - HORIZON)
            if distance > MAX_DISTANCE or area < 60 or h < 6:
                continue
            part = labels == i
            if not (texture[part].max() > CORE_TEXTURE * scale or colored[part].mean() > 0.5):
                continue
            # Use the part near the floor, not whatever is joined on behind it
            rows = labels[max(top, y + h - 24):y + h] == i
            columns = np.flatnonzero(rows.any(axis=0))
            left, right = columns[0], columns[-1] + 1
            to_cm = distance / (FOCAL * WIDTH)
            if (right - left) * to_cm < MIN_WIDTH_CM:
                continue
            shades = lab[..., 0][y:y + h, x:x + w][part[y:y + h, x:x + w]]
            darkest, brightest = np.percentile(shades, (10, 90)) / max(30.0, self.brightness)
            objects.append({'distance': distance,
                            'light': bool(darkest > LIGHT_DARKEST and brightest > LIGHT_BRIGHTEST),
                            'left': (left - WIDTH / 2) * to_cm,
                            'right': (right - WIDTH / 2) * to_cm,
                            'wide': (right - left) > WIDTH * WIDE,
                            'box': [int(left * 2), int((y + SKIP) * 2),
                                    int(right * 2), int((y + h + SKIP) * 2)]})

        # Slowly learn the floor, but not from an object right in front
        if not any(o['distance'] < 45 and not o['wide'] for o in objects):
            self.floor_texture += 0.05 * (near_texture - self.floor_texture)
            self.floor_color = self.floor_color + 0.05 * (near_color - self.floor_color)

        return sorted(objects, key=lambda o: o['distance'])
