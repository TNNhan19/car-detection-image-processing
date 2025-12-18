from ultralytics import YOLO

def detect_video(video_path):
    model = YOLO("models/trained/best.pt")
    model(video_path, show=True)

if __name__ == "__main__":
    detect_video("test_video.mp4")
