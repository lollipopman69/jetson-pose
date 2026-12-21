import numpy as np

def make_features(kp):
    """kp: array of shape (17, 2) with COCO keypoints (x, y) in pixels.
    Returns 24 normalized features, or None if the body is not visible."""
    kp = np.asarray(kp, dtype=np.float32)[5:17]  # shoulders to ankles
    shoulders = (kp[0] + kp[1]) / 2
    hips = (kp[6] + kp[7]) / 2
    scale = np.linalg.norm(shoulders - hips)  # torso length
    if scale < 1e-3:
        return None
    return ((kp - shoulders) / scale).flatten()