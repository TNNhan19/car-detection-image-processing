from ultralytics import YOLO
import os

_MODEL_PATH = "models/pretrained/yolov8n.pt"

if not os.path.exists(_MODEL_PATH):
    raise FileNotFoundError(f"Model not found: {_MODEL_PATH}")

_model = YOLO(_MODEL_PATH)

def detect_car_image(img):
    results = _model(img, verbose=False)
    return results[0].plot()
