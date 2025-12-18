from ultralytics import YOLO
import cv2

def detect_image(image_path):
    model = YOLO("models/trained/best.pt")
    results = model(image_path)

    annotated_img = results[0].plot()
    cv2.imshow("Car Detection", annotated_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    detect_image("dataset/images/test/img001.jpg")
