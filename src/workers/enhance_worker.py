from PyQt5.QtCore import QThread, pyqtSignal
from src.image_processing.enhancement import enhance_full

class EnhanceWorker(QThread):
    finished = pyqtSignal(object)

    def __init__(self, img, gamma, glare, sharpen):
        super().__init__()
        self.img = img
        self.gamma = gamma
        self.glare = glare
        self.sharpen = sharpen

    def run(self):
        out = enhance_full(
            self.img,
            self.gamma,
            self.glare,
            self.sharpen,
            use_heavy_denoise=False
        )
        self.finished.emit(out)
