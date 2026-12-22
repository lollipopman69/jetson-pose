import sys
import joblib
import numpy as np
from jetson_inference import poseNet
from jetson_utils import videoSource, videoOutput, cudaFont
from features import make_features
from smart import SmartMonitor

source = sys.argv[1] if len(sys.argv) > 1 else "/dev/video0"
output = sys.argv[2] if len(sys.argv) > 2 else "display://0"

net = poseNet("resnet18-body", threshold=0.15)
clf = joblib.load("action_model.joblib")
camera = videoSource(source)
display = videoOutput(output)
font = cudaFont()
monitor = SmartMonitor()

while display.IsStreaming():
    img = camera.Capture()
    if img is None:
        continue

    poses = net.Process(img, overlay="links,keypoints")
    label = "no person"
    kp = None

    if len(poses) > 0:
        kp = np.zeros((17, 2), dtype=np.float32)
        ids = set()
        for k in poses[0].Keypoints:
            if k.ID < 17:
                kp[k.ID] = (k.x, k.y)
                ids.add(k.ID)

        # need shoulders to ankles (ids 5 to 16), same as training
        if all(i in ids for i in range(5, 17)):
            feats = make_features(kp)
            if feats is not None:
                label = clf.predict([feats])[0]

    lines = monitor.update(label, kp)
    for i, line in enumerate(lines):
        font.OverlayText(img, img.width, img.height, line, 10, 10 + 40 * i,
                         font.White, font.Gray40)

    display.Render(img)
    display.SetStatus(f"{lines[0]} | {net.GetNetworkFPS():.0f} FPS")