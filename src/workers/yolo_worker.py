from PyQt5.QtCore import QThread, pyqtSignal

class YOLOWorker(QThread):
    finished = pyqtSignal(object)

    def __init__(self, model, img):
        super().__init__()
        self.model = model
        self.img = img

    def run(self):
        results = self.model(self.img, verbose=False)
        out = results[0].plot()
        self.finished.emit(out)
