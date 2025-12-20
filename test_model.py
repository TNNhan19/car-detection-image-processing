from ultralytics import YOLO

model = YOLO("models/pretrained/yolov8n.pt")
results = model("dataset/images/test/img001.jpg", show=True)
