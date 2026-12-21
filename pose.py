import argparse
from jetson_inference import poseNet
from jetson_utils import videoSource, videoOutput

parser = argparse.ArgumentParser()
parser.add_argument("input", default="/dev/video0", nargs="?")
parser.add_argument("output", default="display://0", nargs="?")
parser.add_argument("--network", default="resnet18-body")
parser.add_argument("--threshold", type=float, default=0.15)
args = parser.parse_args()

net = poseNet(args.network, threshold=args.threshold)
camera = videoSource(args.input)
display = videoOutput(args.output)

while display.IsStreaming():
    img = camera.Capture()
    if img is None:
        continue

    poses = net.Process(img, overlay="links,keypoints")
    print(f"{len(poses)} person(s) detected")

    display.Render(img)
    display.SetStatus(f"Pose Estimation | {net.GetNetworkFPS():.0f} FPS")