import cv2
import joblib
from ultralytics import YOLO
from features import make_features

model = YOLO("yolov8n-pose.pt")
clf = joblib.load("action_model.joblib")
cap = cv2.VideoCapture(0)

print("Press q to quit")

while True:
    ok, frame = cap.read()
    if not ok:
        break

    result = model(frame, verbose=False)[0]
    annotated = result.plot()

    label = "no person"
    if result.keypoints is not None and len(result.keypoints.xy) > 0:
        feats = make_features(result.keypoints.xy[0].cpu().numpy())
        if feats is not None:
            label = clf.predict([feats])[0]

    cv2.putText(annotated, label, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
    cv2.imshow("Live", annotated)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()