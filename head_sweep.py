"""
Looks left and right with the distance sensor while the robot drives.

The camera and the sensor turn together, so the program needs to know which way
the head was pointing for every picture and distance. The order is ahead, left,
ahead, right, and the head always comes back to the middle after each side.
"""

SWEEP_ANGLE = 30        # Degrees to each side
HEAD_SETTLE = 0.2       # Time for the head to arrive and stop shaking (seconds)
AHEAD_TIME = 0.25       # Look ahead at least this long between sides
SIDE_TIME = 0.2         # Look to the side this long
SIDE_LIMIT = 0.5        # Give up on a side if the sensor doesn't answer by then
SIDE_MEMORY = 2.0       # How long a side distance counts


class HeadSweep:
    def __init__(self, move, center=90):
        """move(angle) turns the head; angles below center look left"""
        self.move = move
        self.center = center
        self.side = None            # 'left', 'right' or None (ahead)
        self.next_side = 'left'
        self.settled_at = 0         # When the head stops moving
        self.forget()

    def forget(self):
        """Drop the side distances, e.g. after turning"""
        self.distances = {}
        self.people = 0

    def look(self, side, now):
        angle = {'left': -SWEEP_ANGLE, 'right': SWEEP_ANGLE}.get(side, 0)
        self.side = side
        self.settled_at = now + HEAD_SETTLE
        self.people = 0
        self.move(self.center + angle)

    def look_ahead(self, now):
        if self.side:
            self.look(None, now)

    def settled(self, now):
        return now >= self.settled_at

    def start_side(self, now):
        """Look to the next side, if it has looked ahead for long enough"""
        if self.side is None and now - self.settled_at >= AHEAD_TIME:
            self.look(self.next_side, now)
            self.next_side = 'right' if self.next_side == 'left' else 'left'

    def remember(self, distance, now):
        self.distances[self.side] = (distance, now)

    def knows_both_sides(self):
        """Has it looked both ways since it last turned?"""
        return len(self.distances) == 2

    def distance(self, side, now):
        """Latest distance on that side, or None if there isn't a recent one"""
        distance, when = self.distances.get(side, (None, 0))
        return distance if now - when <= SIDE_MEMORY else None
