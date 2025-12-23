from ultralytics import YOLO
import os

_MODEL_PATH = "models/pretrained/yolov8n.pt"

if not os.path.exists(_MODEL_PATH):
    raise FileNotFoundError(f"Model not found: {_MODEL_PATH}")

_model = YOLO(_MODEL_PATH)

CLASS_NAMES = {
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck"
}

VEHICLE_CLASS_IDS = set(CLASS_NAMES.keys())

def detect_vehicles(img, conf=0.25):
    r = _model(img, verbose=False)[0]
    dets = []
    if r.boxes is None:
        return dets

    xyxy = r.boxes.xyxy
    cls = r.boxes.cls
    cf = r.boxes.conf

    for b, c, s in zip(xyxy, cls, cf):
        cid = int(c)
        score = float(s)

        if cid not in VEHICLE_CLASS_IDS:
            continue
        if score < conf:
            continue

        x1, y1, x2, y2 = b.cpu().numpy().tolist()
        label = CLASS_NAMES[cid]

        dets.append((
            float(x1),
            float(y1),
            float(x2),
            float(y2),
            label,
            score
        ))

    return dets
