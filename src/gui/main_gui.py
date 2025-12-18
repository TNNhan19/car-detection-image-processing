import sys
import cv2
from PyQt5.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton,
    QFileDialog, QVBoxLayout, QHBoxLayout, QGroupBox
)
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import Qt
from ultralytics import YOLO


class CarDetectionApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Car Detection & Image Processing")
        self.setFixedSize(1000, 650)

        self.model = YOLO("models/pretrained/yolov8n.pt")
        self.image_path = None
        self.current_img = None
        self.init_ui()

    def init_ui(self):
        # ===== HEADER =====
        header = QLabel("CAR DETECTION USING IMAGE PROCESSING & YOLO")
        header.setAlignment(Qt.AlignCenter)
        header.setStyleSheet("""
            font-size: 20px;
            font-weight: bold;
            padding: 10px;
        """)

        # ===== IMAGE DISPLAY (LEFT) =====
        self.image_label = QLabel("Image Preview")
        self.image_label.setFixedSize(650, 450)
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("""
            border: 2px solid #7f8c8d;
            font-size: 16px;
            color: gray;
        """)

        # ===== TOOL PANEL (RIGHT) =====
        tool_box = QGroupBox("Tools")
        tool_box.setFixedWidth(280)

        load_btn = QPushButton("Load Image")
        detect_btn = QPushButton("Detect Car (YOLO)")
        gray_btn = QPushButton("Grayscale")
        blur_btn = QPushButton("Gaussian Blur")
        edge_btn = QPushButton("Canny Edge")
        clear_btn = QPushButton("Clear")

        for btn in (load_btn, detect_btn, gray_btn, blur_btn, edge_btn, clear_btn):
            btn.setFixedHeight(40)
            btn.setStyleSheet("""
                QPushButton {
                    font-size: 14px;
                    border-radius: 6px;
                    background-color: #3498db;
                    color: white;
                }
                QPushButton:hover {
                    background-color: #2980b9;
                }
            """)

        clear_btn.setStyleSheet("""
            QPushButton {
                background-color: #e74c3c;
                color: white;
            }
            QPushButton:hover {
                background-color: #c0392b;
            }
        """)

        load_btn.clicked.connect(self.load_image)
        detect_btn.clicked.connect(self.detect_car)
        gray_btn.clicked.connect(self.to_grayscale)
        blur_btn.clicked.connect(self.apply_blur)
        edge_btn.clicked.connect(self.detect_edge)
        clear_btn.clicked.connect(self.clear_image)

        tool_layout = QVBoxLayout()
        tool_layout.addWidget(load_btn)
        tool_layout.addWidget(detect_btn)
        tool_layout.addSpacing(10)
        tool_layout.addWidget(gray_btn)
        tool_layout.addWidget(blur_btn)
        tool_layout.addWidget(edge_btn)
        tool_layout.addStretch()
        tool_layout.addWidget(clear_btn)

        tool_box.setLayout(tool_layout)

        # ===== CENTER LAYOUT =====
        center_layout = QHBoxLayout()
        center_layout.addWidget(self.image_label)
        center_layout.addWidget(tool_box)

        # ===== FOOTER =====
        footer = QLabel("Student: __________ | Course: Digital Image Processing")
        footer.setAlignment(Qt.AlignCenter)
        footer.setStyleSheet("color: gray; padding: 8px;")

        # ===== MAIN LAYOUT =====
        main_layout = QVBoxLayout()
        main_layout.addWidget(header)
        main_layout.addLayout(center_layout)
        main_layout.addWidget(footer)

        self.setLayout(main_layout)

    # ===== FUNCTIONS =====
    def load_image(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select Image", "", "Images (*.jpg *.png *.jpeg)"
        )
        if file_path:
            self.image_path = file_path
            self.current_img = cv2.imread(file_path)
            self.show_image(self.current_img)

    def detect_car(self):
        if self.image_path is None:
            return
        results = self.model(self.image_path)
        detected = results[0].plot()
        self.current_img = detected
        self.show_image(detected)

    def to_grayscale(self):
        if self.current_img is None:
            return
        gray = cv2.cvtColor(self.current_img, cv2.COLOR_BGR2GRAY)
        self.current_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        self.show_image(self.current_img)

    def apply_blur(self):
        if self.current_img is None:
            return
        blurred = cv2.GaussianBlur(self.current_img, (9, 9), 0)
        self.current_img = blurred
        self.show_image(blurred)

    def detect_edge(self):
        if self.current_img is None:
            return
        gray = cv2.cvtColor(self.current_img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 100, 200)
        self.current_img = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        self.show_image(self.current_img)

    def clear_image(self):
        self.image_label.setText("Image Preview")
        self.image_label.setPixmap(QPixmap())
        self.image_path = None
        self.current_img = None

    def show_image(self, img):
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, ch = img_rgb.shape
        qt_img = QImage(img_rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_img).scaled(
            self.image_label.width(),
            self.image_label.height(),
            Qt.KeepAspectRatio
        )
        self.image_label.setPixmap(pixmap)


def run_app():
    app = QApplication(sys.argv)
    window = CarDetectionApp()
    window.show()
    sys.exit(app.exec_())
