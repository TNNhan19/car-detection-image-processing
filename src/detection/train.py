from ultralytics import YOLO

def train_model():
    model = YOLO("models/pretrained/yolov8n.pt")

    model.train(
        data="models/config/data.yaml",
        epochs=50,
        imgsz=640,
        batch=16,
        device=0
    )

if __name__ == "__main__":
    train_model()
