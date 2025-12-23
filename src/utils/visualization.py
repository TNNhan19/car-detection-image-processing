import cv2
import time

class FPSCounter:
    def __init__(self):
        self.prev = time.time()
        self.fps = 0

    def update(self):
        now = time.time()
        self.fps = 1.0 / (now - self.prev)
        self.prev = now
        return self.fps

def draw_info(frame, fps, infer_time):
    cv2.putText(frame, f"FPS: {fps:.1f}", (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(frame, f"Infer: {infer_time*1000:.1f} ms", (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
