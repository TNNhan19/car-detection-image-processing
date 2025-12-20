import cv2
import time
import numpy as np
from ultralytics import YOLO

from src.image_processing.condition import detect_image_conditions
from src.image_processing.enhancement import enhance_frame
from src.tracking.sort_tracker import VehicleTracker
from src.utils.visualization import FPSCounter, draw_info


def detect_car_video(video_path, output_path="output.mp4", skip_frame=2):
    model = YOLO("models/pretrained/yolov8n.pt")
    tracker = VehicleTracker()
    fps_counter = FPSCounter()

    cap = cv2.VideoCapture(video_path)
    w, h = int(cap.get(3)), int(cap.get(4))
    fps = cap.get(cv2.CAP_PROP_FPS)

    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (w, h)
    )

    frame_id = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_id += 1
        if frame_id % skip_frame != 0:
            writer.write(frame)
            continue

        t0 = time.time()

        conditions = detect_image_conditions(frame)
        enhanced = enhance_frame(frame, conditions)

        results = model(enhanced, verbose=False)[0]
        infer_time = time.time() - t0

        dets = []
        for box, cls, conf in zip(results.boxes.xyxy,
                                  results.boxes.cls,
                                  results.boxes.conf):
            if int(cls) in [2, 5, 7]:
                x1, y1, x2, y2 = box.cpu().numpy()
                dets.append([x1, y1, x2, y2, conf.cpu().item()])

        dets = np.array(dets)
        tracks = tracker.update(dets)

        for x1, y1, x2, y2, tid in tracks:
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0,255,0), 2)
            cv2.putText(frame, f"ID {int(tid)}", (int(x1), int(y1)-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        fps_val = fps_counter.update()
        draw_info(frame, fps_val, infer_time)

        writer.write(frame)
        cv2.imshow("Car Detection Video", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    print("Saved:", output_path)


if __name__ == "__main__":
    detect_car_video("input_video.mp4")
