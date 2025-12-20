import sys
import cv2
from PyQt5.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton,
    QFileDialog, QVBoxLayout, QHBoxLayout,
    QGroupBox, QSlider
)
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import Qt, QThread, pyqtSignal

from src.image_processing.enhancement import enhance_preview, enhance_full
from src.image_processing.condition import detect_image_conditions
from src.detection.detect_image import detect_car_image
from src.gui.video_player import VideoPlayer


class EnhanceWorker(QThread):
    finished = pyqtSignal(object)

    def __init__(self, img, gamma, glare, sharpen):
        super().__init__()
        self.img = img
        self.gamma = gamma
        self.glare = glare
        self.sharpen = sharpen

    def run(self):
        out = enhance_full(self.img, self.gamma, self.glare, self.sharpen)
        self.finished.emit(out)


class CarDetectionApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Car Detection & Image Processing")
        self.setFixedSize(1100, 700)

        self.original_img = None
        self.preview_img = None
        self.enhanced_full_img = None

        self.video_player = VideoPlayer(self)

        self.init_ui()

    def init_ui(self):
        header = QLabel("CAR DETECTION USING IMAGE PROCESSING & YOLO")
        header.setAlignment(Qt.AlignCenter)
        header.setStyleSheet("font-size:20px;font-weight:bold;padding:10px;")

        self.image_label = QLabel("Image / Video Preview")
        self.image_label.setFixedSize(650, 450)
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("border:2px solid #7f8c8d;color:gray;")

        tool_box = QGroupBox("Tools")
        tool_box.setFixedWidth(300)

        load_img_btn = QPushButton("Load Image")
        load_video_btn = QPushButton("Load Video")
        open_cam_btn = QPushButton("Open Camera")
        detect_btn = QPushButton("Detect Car (YOLO)")
        enhance_btn = QPushButton("Apply Image Enhancement")
        clear_btn = QPushButton("Clear")

        for btn in (load_img_btn, load_video_btn, open_cam_btn, detect_btn, enhance_btn, clear_btn):
            btn.setFixedHeight(40)
            btn.setStyleSheet("background:#3498db;color:white;border-radius:6px;")

        load_video_btn.setStyleSheet("background:#1abc9c;color:white;border-radius:6px;")
        open_cam_btn.setStyleSheet("background:#9b59b6;color:white;border-radius:6px;")
        clear_btn.setStyleSheet("background:#e74c3c;color:white;border-radius:6px;")

        self.gamma_slider = QSlider(Qt.Horizontal)
        self.gamma_slider.setRange(5, 30)
        self.gamma_slider.setValue(15)

        self.glare_slider = QSlider(Qt.Horizontal)
        self.glare_slider.setRange(10, 40)
        self.glare_slider.setValue(20)

        self.sharpen_slider = QSlider(Qt.Horizontal)
        self.sharpen_slider.setRange(0, 20)
        self.sharpen_slider.setValue(5)

        self.gamma_slider.valueChanged.connect(self.update_preview)
        self.glare_slider.valueChanged.connect(self.update_preview)
        self.sharpen_slider.valueChanged.connect(self.update_preview)

        load_img_btn.clicked.connect(self.load_image)
        load_video_btn.clicked.connect(self.load_video)
        open_cam_btn.clicked.connect(self.open_camera)
        enhance_btn.clicked.connect(self.apply_enhancement)
        detect_btn.clicked.connect(self.detect_car)
        clear_btn.clicked.connect(self.clear_all)

        layout = QVBoxLayout()
        layout.addWidget(load_img_btn)
        layout.addWidget(load_video_btn)
        layout.addWidget(open_cam_btn)
        layout.addWidget(detect_btn)
        layout.addWidget(enhance_btn)
        layout.addWidget(QLabel("Gamma"))
        layout.addWidget(self.gamma_slider)
        layout.addWidget(QLabel("Glare Reduction"))
        layout.addWidget(self.glare_slider)
        layout.addWidget(QLabel("Sharpen"))
        layout.addWidget(self.sharpen_slider)
        layout.addStretch()
        layout.addWidget(clear_btn)

        tool_box.setLayout(layout)

        center = QHBoxLayout()
        center.addWidget(self.image_label)
        center.addWidget(tool_box)

        main = QVBoxLayout()
        main.addWidget(header)
        main.addLayout(center)
        self.setLayout(main)

    def load_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Image", "", "Images (*.jpg *.png *.jpeg *.webp)"
        )
        if not path:
            return

        self.video_player.stop()
        self.video_player.set_detect(False)
        self.video_player.set_enhance(False)

        self.original_img = cv2.imread(path)
        if self.original_img is None:
            return

        self.preview_img = cv2.resize(self.original_img, None, fx=0.5, fy=0.5)
        self.enhanced_full_img = None

        conditions = detect_image_conditions(self.original_img)
        for c in conditions:
            print(c)

        self.show_image(self.preview_img)

    def load_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Video", "", "Videos (*.mp4 *.avi *.mov *.mkv)"
        )
        if not path:
            return

        self.original_img = None
        self.preview_img = None
        self.enhanced_full_img = None

        self.video_player.load_video(path)

    def open_camera(self):
        self.original_img = None
        self.preview_img = None
        self.enhanced_full_img = None

        self.video_player.load_camera(0)

    def update_preview(self):
        if self.preview_img is None:
            return

        img = enhance_preview(
            self.preview_img.copy(),
            self.gamma_slider.value() / 10.0,
            self.glare_slider.value() / 10.0,
            self.sharpen_slider.value() / 10.0
        )
        self.show_image(img)

    def apply_enhancement(self):
        if self.video_player.cap:
            self.video_player.set_enhance(True)
            return

        if self.original_img is None:
            return

        self.worker = EnhanceWorker(
            self.original_img.copy(),
            self.gamma_slider.value() / 10.0,
            self.glare_slider.value() / 10.0,
            self.sharpen_slider.value() / 10.0
        )
        self.worker.finished.connect(self.on_enhanced)
        self.worker.start()

    def on_enhanced(self, img):
        self.enhanced_full_img = img
        preview = cv2.resize(img, None, fx=0.5, fy=0.5)
        self.show_image(preview)

    def detect_car(self):
        if self.video_player.cap:
            self.video_player.set_detect(True)
            return

        img = self.enhanced_full_img if self.enhanced_full_img is not None else self.original_img
        if img is None:
            return

        detected = detect_car_image(img)
        self.show_image(detected)

    def clear_all(self):
        self.video_player.stop()
        self.video_player.set_detect(False)
        self.video_player.set_enhance(False)

        self.image_label.clear()
        self.original_img = None
        self.preview_img = None
        self.enhanced_full_img = None

        self.gamma_slider.setValue(15)
        self.glare_slider.setValue(20)
        self.sharpen_slider.setValue(5)

    def show_image(self, img):
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, ch = img_rgb.shape
        qimg = QImage(img_rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg).scaled(
            self.image_label.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        self.image_label.setPixmap(pixmap)

    def timerEvent(self, event):
        self.video_player.update()


def run_app():
    app = QApplication(sys.argv)
    win = CarDetectionApp()
    win.show()
    sys.exit(app.exec_())
