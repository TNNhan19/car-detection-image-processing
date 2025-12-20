import numpy as np
from src.tracking.sort import Sort

class VehicleTracker:
    def __init__(self):
        self.tracker = Sort(max_age=20, min_hits=3, iou_threshold=0.3)

    def update(self, detections):
        if len(detections) == 0:
            return np.empty((0, 5))
        return self.tracker.update(detections)
