import cv2

class ROIManager:
    def __init__(self):
        self.rois = {}
        self.counted_ids = {}

    def add_roi(self, name, x1, y1, x2, y2):
        self.rois[name] = (x1, y1, x2, y2)
        self.counted_ids[name] = set()

    def reset(self):
        for name in self.counted_ids:
            self.counted_ids[name].clear()

    def point_in_roi(self, cx, cy, roi):
        x1, y1, x2, y2 = roi
        return x1 <= cx <= x2 and y1 <= cy <= y2

    def update(self, track_id, bbox):
        x1, y1, x2, y2 = bbox
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)

        for name, roi in self.rois.items():
            if track_id in self.counted_ids[name]:
                continue
            if self.point_in_roi(cx, cy, roi):
                self.counted_ids[name].add(track_id)

    def get_counts(self):
        return {name: len(ids) for name, ids in self.counted_ids.items()}

    def draw(self, frame):
        for name, roi in self.rois.items():
            x1, y1, x2, y2 = roi
            count = len(self.counted_ids[name])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(
                frame,
                f"{name}: {count}",
                (x1, y1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 0, 0),
                2
            )
