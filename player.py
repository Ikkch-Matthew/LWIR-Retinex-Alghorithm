import sys
import numpy as np
from PyQt5.QtWidgets import (QApplication, QWidget, QLabel,
                             QVBoxLayout, QPushButton)
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import QTimer, Qt
import cv2

########################################################

def gaussian_kernel_1d(sigma, radius_factor=8.0):
    radius = max(1, int(radius_factor * sigma))
    x      = np.arange(-radius, radius + 1, dtype=np.int16)
    kernel = np.exp(-(x * x) / (2.0 * sigma * sigma))
    return kernel / kernel.sum()

def fast_gaussian_blur(img_f32, sigma, bordertype):
    h, w = img_f32.shape

    if sigma > 30:
        scale            = max(1, int(round(sigma / 8.0)))
        small_w, small_h = max(1, w // scale), max(1, h // scale)
        small            = cv2.resize(img_f32, (small_w, small_h), interpolation=cv2.INTER_AREA)
        k                = gaussian_kernel_1d(sigma / scale)
        blurred_small    = cv2.sepFilter2D(small, -1, k, k, borderType=bordertype)
        return cv2.resize(blurred_small, (w, h), interpolation=cv2.INTER_LINEAR)

    k = gaussian_kernel_1d(sigma)
    return cv2.sepFilter2D(img_f32, -1, k, k, borderType=bordertype)

def do_retinex(img, sigmas, alphas):
    f = img.astype(np.float32)

    blured0 = fast_gaussian_blur(f, sigmas[0], cv2.BORDER_REPLICATE)
    blured1 = fast_gaussian_blur(f, sigmas[1], cv2.BORDER_REPLICATE)
    blured2 = fast_gaussian_blur(f, sigmas[2], cv2.BORDER_REPLICATE)

    retinex0 = f - blured0
    retinex1 = f - blured1
    retinex2 = f - blured2

    retinex   = (alphas[0]*retinex0 + alphas[1]*retinex1 + alphas[2]*retinex2)/3


    p_low, p_high = np.percentile(retinex, (0.1, 99.9))
    clipped       = np.clip(retinex, p_low, p_high)

    res = ((clipped - p_low) / (p_high - p_low + 1e-12)*65535).astype(np.uint16)

    return res

########################################################
def myclahe(f, clipLimit):

    f = f.astype(np.uint16)
    H, W = f.shape

    out = np.empty((512,640))

    htile = H//2  
    wtile = W//2

    t0 = f[:htile, :wtile]
    t1 = f[:htile, wtile:]
    t2 = f[htile:, :wtile]
    t3 = f[htile:, wtile:]

    hist0 = np.bincount(t0.ravel(), minlength=65536)
    hist1 = np.bincount(t0.ravel(), minlength=65536)
    hist2 = np.bincount(t0.ravel(), minlength=65536)
    hist3 = np.bincount(t0.ravel(), minlength=65536)
#   hist0, bin_edges0 = np.histogram(t0,bins=wbine,range=None,density=False,weights=None)
#   hist1, bin_edges1 = np.histogram(t1,bins=wbine,range=None,density=False,weights=None)
#   hist2, bin_edges2 = np.histogram(t2,bins=wbine,range=None,density=False,weights=None)
#   hist3, bin_edges3 = np.histogram(t3,bins=wbine,range=None,density=False,weights=None)

    excess0       = np.maximum(hist0 - clipLimit, 0)
    excess1       = np.maximum(hist1 - clipLimit, 0)
    excess2       = np.maximum(hist2 - clipLimit, 0)
    excess3       = np.maximum(hist3 - clipLimit, 0)
    total_excess0 = np.sum(excess0)
    total_excess1 = np.sum(excess1)
    total_excess2 = np.sum(excess2)
    total_excess3 = np.sum(excess3)

    hist_clipped0 = np.minimum(hist0, clipLimit) + (total_excess0 / len(hist0))
    hist_clipped1 = np.minimum(hist1, clipLimit) + (total_excess1 / len(hist1))
    hist_clipped2 = np.minimum(hist2, clipLimit) + (total_excess2 / len(hist2))
    hist_clipped3 = np.minimum(hist3, clipLimit) + (total_excess3 / len(hist3))

    cdf0 = np.cumsum(hist_clipped0)
    cdf1 = np.cumsum(hist_clipped1)
    cdf2 = np.cumsum(hist_clipped2)
    cdf3 = np.cumsum(hist_clipped3)

    cdf_min0 = cdf0[0]
    cdf_min1 = cdf1[0]
    cdf_min2 = cdf2[0]
    cdf_min3 = cdf3[0]

    lut0 = np.round((cdf0 - cdf_min0) / (cdf0[-1] - cdf_min0) * 65535.0).astype(np.uint16)
    lut1 = np.round((cdf1 - cdf_min1) / (cdf1[-1] - cdf_min1) * 65535.0).astype(np.uint16)
    lut2 = np.round((cdf2 - cdf_min2) / (cdf2[-1] - cdf_min2) * 65535.0).astype(np.uint16)
    lut3 = np.round((cdf3 - cdf_min3) / (cdf3[-1] - cdf_min3) * 65535.0).astype(np.uint16)

    tile_equalized0 = lut0[t0]
    tile_equalized1 = lut1[t1]
    tile_equalized2 = lut2[t2]
    tile_equalized3 = lut3[t3]

    out[:htile, :wtile] = tile_equalized0
    out[:htile, wtile:] = tile_equalized1
    out[htile:, :wtile] = tile_equalized2
    out[htile:, wtile:] = tile_equalized3

    p_low, p_high = np.percentile(out, (0.1, 99.9))
    clipped       = np.clip(out, p_low, p_high)
    res = ((clipped - p_low) / (p_high - p_low + 1e-12)*65535).astype(np.uint16)

    return res

########################################################

def process_frame(frame, mode="FULL"):

    if mode == "CLAHE":
        out = myclahe(frame, 1.2)
    elif mode == "Retinex":
        out  = do_retinex(frame, [4, 100, 250], [2,1,1])
    else:
        retinex  = do_retinex(frame, [4, 100, 250], [2,1,1])
        out = myclahe(retinex, 1.2)

    out = (out / 65535.0) * 255
    return out.astype(np.uint8)

class FrameViewer(QWidget):
    def __init__(self, frames: np.ndarray, fps: float = 25.0, mode="FULL"):
        super().__init__()
        self.frames = frames
        self.idx = 0
        self.mode = mode
        self._last_frame = None

        self.label = QLabel(self)
        self.label.setAlignment(Qt.AlignCenter)
        self.label.setMinimumSize(320, 256)

        btn_stop = QPushButton("Off")
        btn_stop.clicked.connect(self.close)

        layout = QVBoxLayout(self)
        layout.addWidget(self.label, 1)
        layout.addWidget(btn_stop)

        self.setWindowTitle("NPY Viewer")
        self.resize(660, 560)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._next_frame)
        self.timer.start(max(1, int(round(1000.0 / fps))))

        self._next_frame() 

    def _next_frame(self):
        frame = self.frames[self.idx]
        processed = process_frame(frame, self.mode)

        if processed.dtype != np.uint8:
            processed = processed.astype(np.uint8)
        processed = np.ascontiguousarray(processed)

        h, w = processed.shape
        self._last_frame = processed
        qimg = QImage(processed.data, w, h, w, QImage.Format_Grayscale8)

        self.label.setPixmap(QPixmap.fromImage(qimg))

        self.idx = (self.idx + 1) % len(self.frames)


def main():
    if len(sys.argv) > 1:
        npy_path = f"D:/Work2/py/train/{sys.argv[1]}.npy"
    else:
        npy_path = f"D:/Work2/py/train/02.npy"

    frames = np.load(npy_path)
    print(f"Loaded: shape={frames.shape}, dtype={frames.dtype}")
    assert frames.ndim == 3, "Expected (N, H, W)"
    assert frames.dtype == np.uint16, "Expecter uint16"
    assert frames.shape[1:] == (512, 640), "Expecter 512x640"

    app = QApplication(sys.argv)
    viewer = FrameViewer(frames, fps=25.0, mode=sys.argv[2])
    viewer.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
