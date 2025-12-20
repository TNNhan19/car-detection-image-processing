import cv2
from PyQt5.QtCore import QBasicTimer
from src.detection.detect_image import detect_car_image
from src.image_processing.enhancement import enhance_full

class VideoPlayer:
    def __init__(self, gui):
        self.gui = gui
        self.cap = None
        self.timer = QBasicTimer()

        self.enable_detect = False
        self.enable_enhance = False

    def load_video(self, path):
        self._open_capture(cv2.VideoCapture(path))

    def load_camera(self, cam_id=0):
        self._open_capture(cv2.VideoCapture(cam_id))

    def _open_capture(self, cap):
        self.stop()
        self.cap = cap
        self.enable_detect = False
        self.enable_enhance = False
        self.timer.start(30, self.gui)

    def stop(self):
        if self.cap:
            self.cap.release()
            self.cap = None
            self.timer.stop()

    def set_detect(self, enable):
        self.enable_detect = enable

    def set_enhance(self, enable):
        self.enable_enhance = enable

    def update(self):
        if not self.cap:
            return

        ret, frame = self.cap.read()
        if not ret:
            self.stop()
            return

        if self.enable_enhance:
            frame = enhance_full(
                frame,
                self.gui.gamma_slider.value() / 10.0,
                self.gui.glare_slider.value() / 10.0,
                self.gui.sharpen_slider.value() / 10.0
            )

        if self.enable_detect:
            frame = detect_car_image(frame)

        self.gui.show_image(frame)
