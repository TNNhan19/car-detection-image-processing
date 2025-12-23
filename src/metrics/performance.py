import time

class PerformanceMeter:
    def __init__(self):
        self.prev_time = time.time()
        self.fps = 0
        self.infer_time = 0

    def update(self, infer_start):
        now = time.time()
        self.infer_time = (now - infer_start) * 1000
        self.fps = 1.0 / (now - self.prev_time)
        self.prev_time = now
