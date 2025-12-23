import sys
import cv2
import matplotlib.pyplot as plt

from PyQt5.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton,
    QFileDialog, QVBoxLayout, QHBoxLayout,
    QGroupBox, QSlider
)
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QEvent

from src.image_processing.enhancement import enhance_preview, enhance_full
from src.image_processing.condition import detect_image_conditions
from src.detection.detect_image import detect_vehicles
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
        self.original_img = None
        self.preview_img = None
        self.enhanced_full_img = None

        self.video_player = VideoPlayer(self)

        self._roi_drag = False
        self._roi_start = None
        self._disp_map = None

        self.init_ui()

    def init_ui(self):
        header = QLabel("CAR DETECTION")
        header.setAlignment(Qt.AlignCenter)
        header.setStyleSheet("font-size:20px;font-weight:bold;padding:10px;")

        self.image_label = QLabel("Image / Video Preview")
        self.image_label.setMinimumSize(900, 600)
        self.image_label.setSizePolicy(
            self.image_label.sizePolicy().Expanding,
            self.image_label.sizePolicy().Expanding
        )
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("border:2px solid #7f8c8d;color:gray;")
        self.image_label.installEventFilter(self)

        tool_box = QGroupBox("Controls")
        tool_box.setFixedWidth(380)

        # file / source
        load_img_btn = QPushButton("Load Image")
        load_video_btn = QPushButton("Load Video")
        open_cam_btn = QPushButton("Open Camera")

        # video control
        pause_btn = QPushButton("Pause / Resume")
        slower_btn = QPushButton("Slower")
        faster_btn = QPushButton("Faster")
        back_btn = QPushButton("Back 5s")
        forward_btn = QPushButton("Forward 5s")

        # processing
        detect_btn = QPushButton("Detect Vehicles")
        enhance_btn = QPushButton("Enhance")

        # roi
        roi_btn = QPushButton("Enable ROI")
        clear_roi_btn = QPushButton("Clear ROI")
        
        chart_btn = QPushButton("Show Vehicle Chart (30s)")
        chart_btn.setFixedHeight(36)
        chart_btn.setObjectName("purple")
        chart_btn.clicked.connect(self.show_vehicle_chart)

        clear_btn = QPushButton("Clear All")

        buttons = [
            load_img_btn, load_video_btn, open_cam_btn,
            pause_btn, slower_btn, faster_btn,
            back_btn, forward_btn,
            detect_btn, enhance_btn,
            roi_btn, clear_roi_btn,
            clear_btn
        ]

        for b in buttons:
            b.setFixedHeight(36)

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

        pause_btn.clicked.connect(self.video_player.toggle_pause)
        slower_btn.clicked.connect(lambda: self.video_player.set_speed(2.0))
        faster_btn.clicked.connect(lambda: self.video_player.set_speed(0.5))
        back_btn.clicked.connect(lambda: self.video_player.seek_seconds(-5))
        forward_btn.clicked.connect(lambda: self.video_player.seek_seconds(5))

        detect_btn.clicked.connect(self.detect_car)
        enhance_btn.clicked.connect(self.apply_enhancement)

        roi_btn.clicked.connect(lambda: self.video_player.set_roi_mode(True))
        clear_roi_btn.clicked.connect(self.video_player.clear_rois)

        clear_btn.clicked.connect(self.clear_all)

        load_img_btn.setObjectName("blue")
        load_video_btn.setObjectName("blue")
        open_cam_btn.setObjectName("purple")

        pause_btn.setObjectName("orange")
        slower_btn.setObjectName("orange")
        faster_btn.setObjectName("orange")
        back_btn.setObjectName("orange")
        forward_btn.setObjectName("orange")

        detect_btn.setObjectName("green")
        enhance_btn.setObjectName("green")

        roi_btn.setObjectName("pink")
        clear_roi_btn.setObjectName("pink")

        clear_btn.setObjectName("red")


        layout = QVBoxLayout()
        layout.addWidget(load_img_btn)
        layout.addWidget(load_video_btn)
        layout.addWidget(open_cam_btn)
        layout.addSpacing(8)

        layout.addWidget(pause_btn)
        layout.addWidget(slower_btn)
        layout.addWidget(faster_btn)
        layout.addWidget(back_btn)
        layout.addWidget(forward_btn)
        layout.addSpacing(8)

        layout.addWidget(detect_btn)
        layout.addWidget(enhance_btn)
        layout.addSpacing(8)

        layout.addWidget(QLabel("Gamma"))
        layout.addWidget(self.gamma_slider)
        layout.addWidget(QLabel("Glare"))
        layout.addWidget(self.glare_slider)
        layout.addWidget(QLabel("Sharpen"))
        layout.addWidget(self.sharpen_slider)
        layout.addSpacing(8)

        layout.addWidget(roi_btn)
        layout.addWidget(clear_roi_btn)
        layout.addStretch()
        layout.addWidget(clear_btn)

        layout.addWidget(roi_btn)
        layout.addWidget(clear_roi_btn)
        layout.addWidget(chart_btn)


        tool_box.setLayout(layout)

        center = QHBoxLayout()
        center.addWidget(self.image_label)
        center.addWidget(tool_box)

        main = QVBoxLayout()
        main.addWidget(header)
        main.addLayout(center)
        self.setLayout(main)

        self._apply_styles()


    def load_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select Image", "", "Images (*.jpg *.png *.jpeg *.webp)")
        if not path:
            return

        self.video_player.stop()
        self.original_img = cv2.imread(path)
        self.preview_img = cv2.resize(self.original_img, None, fx=0.5, fy=0.5)
        self.enhanced_full_img = None

        cond = detect_image_conditions(self.original_img)
        for c in cond:
            print(c)

        self.show_image(self.preview_img)

    def load_video(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select Video", "", "Videos (*.mp4 *.avi *.mkv)")
        if path:
            self.video_player.load_video(path)

    def open_camera(self):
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

        self.current_img = img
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
        self.current_img = img
        self.preview_img = cv2.resize(img, None, fx=0.5, fy=0.5)
        self.show_image(self.preview_img)

    def detect_car(self):
        if self.video_player.cap:
            self.video_player.set_detect(True)
            return

        if self.current_img is None:
            return

        out = self.current_img.copy()
        dets = detect_vehicles(out)

        h, w = out.shape[:2]
        fs = max(0.7, min(1.2, w / 900.0))
        th = max(2, int(fs * 2))

        for i, d in enumerate(dets, start=1):
            x1, y1, x2, y2, cid, conf = d
            x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 3)
            cv2.putText(
                out,
                f"ID {i} {cid} {conf:.2f}",
                (x1, max(25, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                fs,
                (0, 255, 0),
                th,
                cv2.LINE_AA
            )

        self.current_img = out
        self.show_image(out)


    def clear_all(self):
        self.video_player.stop()
        self.image_label.clear()
        self.original_img = None
        self.preview_img = None
        self.enhanced_full_img = None

    def show_image(self, img):
        self.current_img = img.copy()

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        fh, fw = img_rgb.shape[:2]

        qimg = QImage(img_rgb.data, fw, fh, 3 * fw, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg)

        scaled = pixmap.scaled(
            self.image_label.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )

        lw, lh = self.image_label.width(), self.image_label.height()
        sw, sh = scaled.width(), scaled.height()
        ox = (lw - sw) // 2
        oy = (lh - sh) // 2

        self._disp_map = (fw, fh, sw, sh, ox, oy)
        self.image_label.setPixmap(scaled)


    def eventFilter(self, obj, event):
        if obj is self.image_label and self.video_player.cap and self.video_player.roi_mode:
            if event.type() == QEvent.MouseButtonPress and event.button() == Qt.LeftButton:
                xy = self._label_to_frame_xy(event.pos().x(), event.pos().y())
                if xy is not None:
                    self._roi_drag = True
                    self._roi_start = xy
                    return True
            if event.type() == QEvent.MouseButtonRelease and event.button() == Qt.LeftButton:
                if self._roi_drag and self._roi_start is not None:
                    xy = self._label_to_frame_xy(event.pos().x(), event.pos().y())
                    if xy is not None:
                        self.video_player.add_roi_from_points(self._roi_start, xy)
                    self._roi_drag = False
                    self._roi_start = None
                    return True
        return super().eventFilter(obj, event)

    def timerEvent(self, event):
        self.video_player.update()
    
    def _apply_styles(self):
        self.setStyleSheet("""
            QPushButton {
                border-radius: 12px;
                padding: 6px 10px;
                font-size: 13px;
                font-weight: 500;
            }

            QPushButton:hover {
                opacity: 0.9;
            }

            QPushButton:pressed {
                background-color: #cccccc;
            }

            QPushButton#blue {
                background-color: #dbeafe;
                color: #1e3a8a;
            }

            QPushButton#green {
                background-color: #dcfce7;
                color: #065f46;
            }

            QPushButton#purple {
                background-color: #f3e8ff;
                color: #6b21a8;
            }

            QPushButton#orange {
                background-color: #ffedd5;
                color: #9a3412;
            }

            QPushButton#pink {
                background-color: #fce7f3;
                color: #9d174d;
            }

            QPushButton#red {
                background-color: #fee2e2;
                color: #991b1b;
            }
        """)
    def _label_to_frame_xy(self, lx, ly):
        if self._disp_map is None:
            return None

        fw, fh, sw, sh, ox, oy = self._disp_map
        rx = lx - ox
        ry = ly - oy

        if rx < 0 or ry < 0 or rx >= sw or ry >= sh:
            return None

        fx = int(rx * fw / sw)
        fy = int(ry * fh / sh)
        return fx, fy
    def show_vehicle_chart(self):
        stats = self.video_player.get_roi_stats(
            roi_index=0,
            window_sec=30
        )

        if not stats:
            print("No data to plot")
            return

        labels = list(stats.keys())
        values = list(stats.values())

        plt.figure(figsize=(6, 4))
        plt.bar(labels, values)
        plt.title("Vehicle Count in ROI")
        plt.xlabel("Vehicle Type")
        plt.ylabel("Count")
        plt.tight_layout()
        plt.show()

def run_app():
    app = QApplication(sys.argv)
    win = CarDetectionApp()
    win.show()
    sys.exit(app.exec_())
