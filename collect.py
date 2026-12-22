import csv
import os
import cv2
from ultralytics import YOLO
from features import make_features

LABELS = {
    "1": "standing",
    "2": "hands_up",
    "3": "arms_out",
    "4": "squat",
    "5": "hands_on_head",
    "6": "one_hand_up",
    "7": "hands_on_hips",
    "8": "sitting",
    "9": "arms_crossed",
    "0": "leg_raise",
}

model = YOLO("yolov8n-pose.pt")
cap = cv2.VideoCapture(0)

new_file = not os.path.exists("data.csv")
f = open("data.csv", "a", newline="")
writer = csv.writer(f)
if new_file:
    writer.writerow(["label"] + [f"f{i}" for i in range(24)])

current = None
counts = {name: 0 for name in LABELS.values()}

print("Keys: 8=sitting 9=arms_crossed 0=leg_raise (1-7 as before) | s=stop | q=quit")

while True:
    ok, frame = cap.read()
    if not ok:
        break

    result = model(frame, verbose=False)[0]
    annotated = result.plot()

    if current and result.keypoints is not None and len(result.keypoints.xy) > 0:
        points = result.keypoints.xy[0].cpu().numpy()
        # only save frames where shoulders to ankles are all detected
        if len(points) == 17 and all(p.any() for p in points[5:17]):
            feats = make_features(points)
            if feats is not None:
                writer.writerow([current] + feats.tolist())
                counts[current] += 1

    status = f"Recording: {current} ({counts[current]})" if current else "Not recording"
    cv2.putText(annotated, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Collect", annotated)

    key = chr(cv2.waitKey(1) & 0xFF)
    if key in LABELS:
        current = LABELS[key]
    elif key == "s":
        current = None
    elif key == "q":
        break

f.close()
cap.release()
cv2.destroyAllWindows()