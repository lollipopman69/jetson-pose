"""Signal for Help: open palm with thumb tucked in, then fold the four
fingers down over it. Do it twice within a few seconds."""
import time

import numpy as np

REPEATS = 2          # how many times to fold the fingers
WINDOW = 7.0         # seconds allowed for all repeats
ALERT_SECONDS = 5.0  # how long the alert stays on screen


def hand_state(p):
    """p: (21, 2) hand landmarks in pixels. Returns 'open', 'closed' or None."""
    wrist = p[0]
    palm = np.linalg.norm(p[9] - wrist)
    if palm < 1e-3:
        return None
    # a finger is straight if its tip is farther from the wrist than its middle joint
    straight = [np.linalg.norm(p[tip] - wrist) > 1.1 * np.linalg.norm(p[tip - 2] - wrist)
                for tip in (8, 12, 16, 20)]
    thumb_in = min(np.linalg.norm(p[4] - p[9]), np.linalg.norm(p[4] - p[13])) < 0.7 * palm
    if all(straight) and thumb_in:
        return "open"
    if not any(straight):
        return "closed"
    return None


class HandSignal:
    def __init__(self):
        self.open_time = None
        self.folds = []
        self.alert_until = 0
        self.state = None

    def update(self, hands, now=None):
        """hands: list of (21, 2) arrays. Returns True while the alert is on."""
        now = time.time() if now is None else now
        states = [hand_state(h) for h in hands]
        self.state = "open" if "open" in states else "closed" if "closed" in states else None

        if self.state == "open":
            self.open_time = now
        elif self.state == "closed" and self.open_time and now - self.open_time < 2.0:
            self.folds.append(now)
            self.open_time = None

        self.folds = [t for t in self.folds if now - t < WINDOW]
        if len(self.folds) >= REPEATS:
            self.alert_until = now + ALERT_SECONDS
            self.folds = []
        return now < self.alert_until