import cv2
import time
from PyQt5.QtCore import QBasicTimer

from src.detection.detect_image import detect_vehicles, CLASS_NAMES
from src.image_processing.enhancement import enhance_full


def _iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih

    aa = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    bb = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    den = aa + bb - inter
    if den <= 0:
        return 0.0
    return inter / den


class SimpleTracker:
    def __init__(self, iou_th=0.25, max_age=25):
        self.iou_th = iou_th
        self.max_age = max_age
        self.next_id = 1
        self.tracks = {}
        

    def update(self, dets_xyxy):
        for tid in list(self.tracks.keys()):
            self.tracks[tid]["age"] += 1
            if self.tracks[tid]["age"] > self.max_age:
                del self.tracks[tid]

        used_det = set()

        track_ids = list(self.tracks.keys())
        for tid in track_ids:
            best_j = -1
            best_iou = 0.0
            tb = self.tracks[tid]["bbox"]
            for j, db in enumerate(dets_xyxy):
                if j in used_det:
                    continue
                v = _iou(tb, db)
                if v > best_iou:
                    best_iou = v
                    best_j = j
            if best_j >= 0 and best_iou >= self.iou_th:
                self.tracks[tid]["bbox"] = dets_xyxy[best_j]
                self.tracks[tid]["age"] = 0
                used_det.add(best_j)

        for j, db in enumerate(dets_xyxy):
            if j in used_det:
                continue
            tid = self.next_id
            self.next_id += 1
            self.tracks[tid] = {"bbox": db, "age": 0}

        out = []
        for tid, t in self.tracks.items():
            x1, y1, x2, y2 = t["bbox"]
            cx = int((x1 + x2) * 0.5)
            cy = int((y1 + y2) * 0.5)
            out.append((tid, (x1, y1, x2, y2), (cx, cy)))
        return out


class VideoPlayer:
    def __init__(self, gui):
        self.gui = gui
        self.cap = None
        self.timer = QBasicTimer()

        self.enable_detect = False
        self.enable_enhance = False

        self.roi_mode = False
        self.rois = []
        self.counted_ids = []

        self._last_frame_shape = None
        self._tracker = SimpleTracker()
        self._last_t = time.time()
        self._fps = 0.0
        self._infer_ms = 0.0

        self._paused = False
        self._delay_ms = 16
        self._is_camera = False

        self.roi_events = []
        self.roi_window_sec = 60


    def load_video(self, path):
        self._is_camera = False
        self._open_capture(cv2.VideoCapture(path))

    def load_camera(self, cam_id=0):
        self._is_camera = True
        self._open_capture(cv2.VideoCapture(cam_id))

    def _open_capture(self, cap):
        self.stop()
        self.cap = cap
        self.enable_detect = False
        self.enable_enhance = False
        self.roi_mode = False
        self.rois = []
        self.counted_ids = []
        self._tracker = SimpleTracker()
        self._last_t = time.time()
        self._fps = 0.0
        self._infer_ms = 0.0
        self._paused = False
        self.timer.start(self._delay_ms, self.gui)

    def stop(self):
        if self.cap:
            self.cap.release()
            self.cap = None
        self.timer.stop()

    def set_detect(self, enable):
        self.enable_detect = enable

    def set_enhance(self, enable):
        self.enable_enhance = enable

    def toggle_pause(self):
        self._paused = not self._paused

    def set_speed(self, multiplier):
        base = 16
        self._delay_ms = max(5, int(base * float(multiplier)))
        if self.timer.isActive():
            self.timer.start(self._delay_ms, self.gui)

    def seek_seconds(self, sec):
        if not self.cap or self._is_camera:
            return
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            return
        cur = self.cap.get(cv2.CAP_PROP_POS_FRAMES)
        target = int(cur + float(sec) * fps)
        if target < 0:
            target = 0
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, target)

    def set_roi_mode(self, enable):
        self.roi_mode = enable

    def clear_rois(self):
        self.rois = []
        self.counted_ids = []

    def add_roi_from_points(self, p1, p2):
        if self._last_frame_shape is None:
            return
        x1, y1 = p1
        x2, y2 = p2
        rx1 = min(x1, x2)
        ry1 = min(y1, y2)
        rx2 = max(x1, x2)
        ry2 = max(y1, y2)
        self.rois.append((rx1, ry1, rx2, ry2))
        self.counted_ids.append(set())

    def _update_fps(self):
        now = time.time()
        dt = now - self._last_t
        self._last_t = now
        if dt > 0:
            self._fps = 0.9 * self._fps + 0.1 * (1.0 / dt)

    def _draw_overlay(self, frame):
        h, w = frame.shape[:2]
        fs = max(0.6, min(1.0, w / 900.0))
        th = max(2, int(fs * 2))
        cv2.putText(frame, f"FPS: {self._fps:.1f}", (12, 32), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th, cv2.LINE_AA)
        cv2.putText(frame, f"Infer: {self._infer_ms:.1f} ms", (12, 62), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th, cv2.LINE_AA)
        if self._paused:
            cv2.putText(frame, "PAUSED", (12, 92), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 255), th, cv2.LINE_AA)

    def _draw_rois(self, frame):
        for i, roi in enumerate(self.rois):
            x1, y1, x2, y2 = map(int, roi)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cnt = len(self.counted_ids[i]) if i < len(self.counted_ids) else 0
            cv2.putText(frame, f"ROI {i+1}: {cnt}", (x1, max(20, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2, cv2.LINE_AA)

    def _draw_dets(self, frame, tracks, det_meta_by_track):
        h, w = frame.shape[:2]
        fs = max(0.7, min(1.2, w / 900.0))
        th = max(2, int(fs * 2))

        for tid, bbox, (cx, cy) in tracks:
            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
            cv2.circle(frame, (cx, cy), 3, (0, 0, 255), -1)

            meta = det_meta_by_track.get(tid)
            if meta is None:
                label = f"ID {tid}"
            else:
                cls_id, conf = meta
                if isinstance(cls_id, str):
                    cls_name = cls_id
                else:
                    cls_name = CLASS_NAMES.get(cls_id, "veh")
                label = f"ID {tid} {cls_name} {conf:.2f}"

            cv2.putText(frame, label, (x1, max(25, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 255, 0), th, cv2.LINE_AA)

    def _count_in_rois(self, tracks, det_meta_by_track):
        now = time.time()

        for tid, _, (cx, cy) in tracks:
            for i, roi in enumerate(self.rois):
                x1, y1, x2, y2 = roi

                if tid in self.counted_ids[i]:
                    continue

                if x1 <= cx <= x2 and y1 <= cy <= y2:
                    self.counted_ids[i].add(tid)

                    cls_name = "unknown"
                    if tid in det_meta_by_track:
                        cls_id, _ = det_meta_by_track[tid]
                        if isinstance(cls_id, str):
                            cls_name = cls_id
                        else:
                            cls_name = CLASS_NAMES.get(cls_id, "unknown")

                    self.roi_events.append({
                        "time": now,
                        "roi": i,
                        "class": cls_name
                    })



    def update(self):
        if not self.cap or self._paused:
            return

        ret, frame = self.cap.read()
        if not ret:
            self.stop()
            return

        self._last_frame_shape = frame.shape[:2]
        out = frame.copy()

        if self.enable_enhance:
            out = enhance_full(
                out,
                self.gui.gamma_slider.value() / 10.0,
                self.gui.glare_slider.value() / 10.0,
                self.gui.sharpen_slider.value() / 10.0
            )

        det_meta_by_track = {}

        if self.enable_detect:
            t0 = time.time()
            dets = detect_vehicles(out)
            self._infer_ms = (time.time() - t0) * 1000.0

            det_xyxy = [(d[0], d[1], d[2], d[3]) for d in dets]
            tracks = self._tracker.update(det_xyxy)

            for tid, bbox, _ in tracks:
                best = None
                best_i = 0.0
                for d in dets:
                    iouv = _iou(bbox, (d[0], d[1], d[2], d[3]))
                    if iouv > best_i:
                        best_i = iouv
                        best = d
                if best is not None:
                    det_meta_by_track[tid] = (best[4], best[5])

            self._count_in_rois(tracks, det_meta_by_track)
            self._draw_dets(out, tracks, det_meta_by_track)

        self._draw_rois(out)
        self._update_fps()
        self._draw_overlay(out)

        self.gui.show_image(out)

    def frame_size(self):
        return self._last_frame_shape


    
    def get_roi_stats(self, roi_index=0, window_sec=30):
        now = time.time()
        stats = {}

        for e in self.roi_events:
            if e["roi"] != roi_index:
                continue
            if now - e["time"] > window_sec:
                continue

            cls = e["class"]
            stats[cls] = stats.get(cls, 0) + 1

        return stats
