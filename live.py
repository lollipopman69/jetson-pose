import cv2
import joblib
import mediapipe as mp
import numpy as np
from ultralytics import YOLO
from features import make_features
from smart import SmartMonitor
from hand_signal import HandSignal

model = YOLO("yolov8n-pose.pt")
clf = joblib.load("action_model.joblib")
monitor = SmartMonitor()
signal = HandSignal()

vision = mp.tasks.vision
hand_model = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path="hand_landmarker.task"),
    num_hands=1,
    min_hand_detection_confidence=0.4))


def find_hand(image):
    """Returns (21, 2) pixel landmarks of one hand, or None."""
    rgb = np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    found = hand_model.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not found.hand_landmarks:
        return None
    h, w = image.shape[:2]
    return np.array([(p.x * w, p.y * h) for p in found.hand_landmarks[0]])


def find_hands(frame, kp):
    """Zooms in around each wrist so hands are found from farther away."""
    hands = []
    if kp is not None and kp[5].any() and kp[6].any():
        size = int(2.5 * np.linalg.norm(kp[5] - kp[6]))
        for wrist in (kp[9], kp[10]):
            if not wrist.any() or size < 20:
                continue
            x, y = int(wrist[0]), int(wrist[1])
            x0, y0 = max(x - size // 2, 0), max(y - size * 2 // 3, 0)
            crop = frame[y0:y0 + size, x0:x0 + size]
            if crop.size:
                hand = find_hand(crop)
                if hand is not None:
                    hands.append(hand + (x0, y0))
    if not hands:  # close to the camera: search the whole picture
        hand = find_hand(frame)
        if hand is not None:
            hands.append(hand)
    return hands


cap = cv2.VideoCapture(0)
print("Press q to quit")

while True:
    ok, frame = cap.read()
    if not ok:
        break

    result = model(frame, verbose=False)[0]
    annotated = result.plot()

    label = "no person"
    kp = None
    if result.keypoints is not None and len(result.keypoints.xy) > 0:
        points = result.keypoints.xy[0].cpu().numpy()
        if len(points) == 17:
            kp = points
            feats = make_features(kp)
            if feats is not None:
                label = clf.predict([feats])[0]

    # remove the old hands-up help alert, then add the hand signal one
    lines = [t for t in monitor.update(label, kp) if "HELP" not in t]
    hands = find_hands(frame, kp)
    if signal.update(hands):
        lines.append("!! HELP SIGNAL !!")
    lines.append(f"Hand: {signal.state or '-'}")

    for hand in hands:
        for x, y in hand:
            cv2.circle(annotated, (int(x), int(y)), 3, (255, 0, 255), -1)
    for i, line in enumerate(lines):
        color = (0, 0, 255) if line.startswith("!!") else (0, 255, 0)
        cv2.putText(annotated, line, (10, 40 + 40 * i), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    cv2.imshow("Live", annotated)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()