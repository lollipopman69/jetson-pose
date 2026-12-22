"""Smart features on top of the pose classifier: dancing, leg raise,
arms crossed, help signal and fall alert."""
import time
from collections import Counter, deque

import numpy as np

# ---- settings you can tune ----
DANCE_SPEED = 1.0      # arm speed (torso lengths per second) that counts as moving
DANCE_SECONDS = 2.5    # how long you must keep moving
HELP_SECONDS = 1.0     # hold both hands above your head this long
FALL_SECONDS = 1.0     # body flat this long for a fall alert
FALL_GAP = 0.7         # ignore detection dropouts shorter than this
LEG_LIFT = 0.25        # ankle height difference (torso lengths) for leg_raise


class SmartMonitor:
    def __init__(self):
        self.labels = deque()   # (time, label), for smoothing
        self.arms = deque()     # (time, arm positions relative to the body)
        self.moving = deque()   # (time, True/False)
        self.help_since = None
        self.fall_since = None
        self.last_flat = 0

    def update(self, label, kp, now=None):
        """label: classifier output. kp: (17, 2) array with zeros for
        missing points, or None if nobody is visible.
        Returns a list of text lines to show on screen."""
        now = time.time() if now is None else now

        # most common label over the last 0.5 s (stops flickering)
        self.labels.append((now, label))
        while now - self.labels[0][0] > 0.5:
            self.labels.popleft()
        smooth = Counter(l for _, l in self.labels).most_common(1)[0][0]

        # arms crossed is decided by wrist positions, not the classifier
        if self._arms_crossed(kp):
            smooth = "arms_crossed"
        elif smooth == "arms_crossed":
            smooth = "standing"

        # standing vs leg raise is decided by ankle heights
        if smooth in ("standing", "leg_raise"):
            raised = self._leg_raised(kp)
            if raised is not None:
                smooth = "leg_raise" if raised else "standing"

        dancing = self._dancing(kp, now)

        # help signal: both wrists well above the head
        if self._hands_high(kp):
            self.help_since = self.help_since or now
        else:
            self.help_since = None

        # fall: start on a flat body, survive short dropouts
        if self._is_flat(kp):
            self.fall_since = self.fall_since or now
            self.last_flat = now
        elif now - self.last_flat > FALL_GAP:
            self.fall_since = None

        action = "dancing" if dancing else smooth
        lines = [f"Action: {action}"]
        if self.help_since and now - self.help_since >= HELP_SECONDS:
            lines.append("!! HELP SIGNAL !!")
        if self.fall_since and now - self.fall_since >= FALL_SECONDS:
            lines.append("!! FALL DETECTED !!")
        return lines

    def _dancing(self, kp, now):
        ids = [5, 6, 7, 8, 9, 10, 11, 12]  # shoulders, elbows, wrists, hips
        if kp is None or not all(kp[i].any() for i in ids):
            self.arms.clear()
            self.moving.clear()
            return False

        shoulders = (kp[5] + kp[6]) / 2
        torso = np.linalg.norm(shoulders - (kp[11] + kp[12]) / 2)
        if torso < 1e-3:
            return False
        self.arms.append((now, (kp[7:11] - shoulders) / torso))

        # compare with the position about 0.2 s ago
        while len(self.arms) > 1 and now - self.arms[1][0] >= 0.2:
            self.arms.popleft()
        then, old = self.arms[0]
        if now - then < 0.2:
            return False
        speed = np.linalg.norm(self.arms[-1][1] - old, axis=1).mean() / (now - then)

        self.moving.append((now, speed > DANCE_SPEED))
        while now - self.moving[0][0] > DANCE_SECONDS:
            self.moving.popleft()
        enough_time = now - self.moving[0][0] >= DANCE_SECONDS * 0.8
        return enough_time and np.mean([m for _, m in self.moving]) > 0.6

    def _arms_crossed(self, kp):
        if kp is None or not all(kp[i].any() for i in [5, 6, 9, 10, 11, 12]):
            return False
        shoulder_y = (kp[5][1] + kp[6][1]) / 2
        torso = (kp[11][1] + kp[12][1]) / 2 - shoulder_y
        if torso <= 0:
            return False
        # left and right wrists are in the opposite order to the shoulders
        swapped = (kp[9][0] - kp[10][0]) * (kp[5][0] - kp[6][0]) < 0
        at_chest = all(-0.2 < (kp[i][1] - shoulder_y) / torso < 0.9 for i in [9, 10])
        return swapped and at_chest

    def _leg_raised(self, kp):
        """True/False, or None if the ankles are not visible."""
        if kp is None or not all(kp[i].any() for i in [5, 6, 11, 12, 15, 16]):
            return None
        torso = np.linalg.norm((kp[5] + kp[6]) / 2 - (kp[11] + kp[12]) / 2)
        if torso < 1e-3:
            return None
        # one ankle clearly higher than the other
        return abs(kp[15][1] - kp[16][1]) / torso > LEG_LIFT

    def _hands_high(self, kp):
        if kp is None or not all(kp[i].any() for i in [0, 5, 6, 9, 10]):
            return False
        # nose height, minus a margin so hands_on_head does not count
        width = np.linalg.norm(kp[5] - kp[6])
        limit = kp[0][1] - 0.4 * width
        return kp[9][1] < limit and kp[10][1] < limit

    def _is_flat(self, kp):
        if kp is None:
            return False
        seen = np.array([p for p in kp if p.any()])
        if len(seen) < 6:
            return False
        # torso visible: is shoulders-to-hips closer to flat than upright?
        if all(kp[i].any() for i in [5, 6, 11, 12]):
            dx, dy = (kp[11] + kp[12]) / 2 - (kp[5] + kp[6]) / 2
            return abs(dx) > 1.2 * abs(dy)
        # otherwise: is the visible body clearly wider than it is tall?
        width, height = seen.max(axis=0) - seen.min(axis=0)
        return width > 1.3 * height