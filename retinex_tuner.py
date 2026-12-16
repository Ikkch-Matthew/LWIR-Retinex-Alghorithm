import sys
import os
os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)
import numpy as np
from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)
import cv2

# ==========================================
# 1. ЯДРО АЛГОРИТМА (твои функции без изменений)
# ==========================================
def gaussian_kernel_1d(sigma, radius_factor=8.0):
    sigma = max(1e-3, float(sigma))  # защита от деления на 0
    radius = max(1, int(radius_factor * sigma))
    x = np.arange(-radius, radius + 1, dtype=np.int16)
    kernel = np.exp(-(x * x) / (2.0 * sigma * sigma))
    return kernel / kernel.sum()


def fast_gaussian_blur(img_f32, sigma, bordertype=cv2.BORDER_REFLECT):
    h, w = img_f32.shape

    if sigma > 30:
        scale = max(1, int(round(sigma / 8.0)))
        small_w, small_h = max(1, w // scale), max(1, h // scale)
        small = cv2.resize(
            img_f32, (small_w, small_h), interpolation=cv2.INTER_AREA
        )
        k = gaussian_kernel_1d(sigma / scale)
        blurred_small = cv2.sepFilter2D(small, -1, k, k, borderType=bordertype)
        return cv2.resize(blurred_small, (w, h), interpolation=cv2.INTER_LINEAR)

    k = gaussian_kernel_1d(sigma)
    return cv2.sepFilter2D(img_f32, -1, k, k, borderType=bordertype)


def compute_msr(img_f32, sigmas, alphas):
    retinex_sum = np.zeros_like(img_f32, dtype=np.float32)

    for sigma, alpha in zip(sigmas, alphas):
        if alpha == 0:
            continue
        blurred = fast_gaussian_blur(img_f32, sigma, cv2.BORDER_REFLECT)
        retinex_component = img_f32 - blurred
        retinex_sum += alpha * retinex_component

    return retinex_sum / 3.0

def evaluate_uint16(img):
    if img.dtype != np.uint16:
        raise ValueError(f"Expected {img.dtype}")

    norm = img.astype(np.float64) / 65535.0

    laplacian_var = cv2.Laplacian(norm, cv2.CV_64F).var() * 1e4

    gx = cv2.Sobel(norm, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(norm, cv2.CV_64F, 0, 1, ksize=3)
    tenengrad = np.mean(gx**2 + gy**2) * 1e4

    rms_contrast = np.std(img)

    mean = np.mean(img)

    counts = np.bincount(img.ravel(), minlength=65536)
    probs = counts[counts > 0] / img.size
    entropy = -np.sum(probs * np.log2(probs))

    low_thresh = 300
    high_thresh = 65235
    clipped_pixels = np.mean((img <= low_thresh) | (img >= high_thresh)) * 100

    h, w = norm.shape
    noise_kernel = np.array([[1, -2, 1],
                             [-2, 4, -2],
                             [1, -2, 1]], dtype=np.float64)
    sigma_noise = np.sum(np.abs(cv2.filter2D(norm, -1, noise_kernel)))
    sigma_noise = sigma_noise * np.sqrt(0.5 * np.pi) / (6 * (w - 2) * (h - 2)) * 1e4

    pique_score = 5.0 #, activity_mask, artifact_mask, noise_mask = piqe(img)
    #if mode == 'PIQE': pique_score, activity_mask, artifact_mask, noise_mask = piqe(img)

    return {
        "sharpness_lap"   : round(float(laplacian_var), 3),
        "detail_tenengrad": round(float(tenengrad), 3),
        "contrast_rms"    : round(float(rms_contrast), 1),
        "entropy_16bit"   : round(float(entropy), 3),
        "noise_est"       : round(float(sigma_noise), 3),
        #"pique_score"     : round(float(1/pique_score), 3),
        "img_mean"        : round(float(mean/65536), 3),
        "clipped_%"       : round(float(clipped_pixels), 2)
    }

# ==========================================
# 2. ВИДЖЕТ УПРАВЛЕНИЯ ОДНИМ МАСШТАБОМ
# ==========================================
class ScaleControlWidget(QGroupBox):

    params_changed = pyqtSignal()

    def __init__(self, title, init_min, init_max, init_sigma, init_alpha=1.0, parent=None):
        super().__init__(title, parent)
        self.slider_scale = 10  # шаг слайдера 0.1

        layout = QVBoxLayout(self)

        # Верхний ряд: Min, Max, Alpha
        top_row = QHBoxLayout()

        self.spin_min = self._create_spinbox(0.1, 5000.0, init_min, 1.0)
        self.spin_max = self._create_spinbox(0.2, 5000.0, init_max, 1.0)
        self.spin_alpha = self._create_spinbox(-10.0, 10.0, init_alpha, 0.1)

        top_row.addWidget(QLabel("Min:"))
        top_row.addWidget(self.spin_min)
        top_row.addWidget(QLabel("Max:"))
        top_row.addWidget(self.spin_max)
        top_row.addSpacing(15)
        top_row.addWidget(QLabel("Alpha (вес):"))
        top_row.addWidget(self.spin_alpha)

        # Нижний ряд: Ползунок Sigma и точное числовое поле Sigma
        bottom_row = QHBoxLayout()
        self.slider = QSlider(Qt.Horizontal)
        self.spin_sigma = self._create_spinbox(init_min, init_max, init_sigma, 0.5)

        bottom_row.addWidget(QLabel("Sigma:"))
        bottom_row.addWidget(self.slider, stretch=1)
        bottom_row.addWidget(self.spin_sigma)

        layout.addLayout(top_row)
        layout.addLayout(bottom_row)

        # Подключение сигналов
        self.spin_min.valueChanged.connect(self._update_bounds)
        self.spin_max.valueChanged.connect(self._update_bounds)
        self.slider.valueChanged.connect(self._on_slider_moved)
        self.spin_sigma.valueChanged.connect(self._on_spin_sigma_changed)
        self.spin_alpha.valueChanged.connect(lambda: self.params_changed.emit())

        # Инициализация границ
        self._update_bounds()

    def _create_spinbox(self, min_val, max_val, val, step):
        sb = QDoubleSpinBox()
        sb.setRange(min_val, max_val)
        sb.setValue(val)
        sb.setSingleStep(step)
        sb.setDecimals(1)
        return sb

    def _update_bounds(self):
        min_v = self.spin_min.value()
        max_v = self.spin_max.value()

        # Не даем минимуму стать больше максимума
        if min_v >= max_v:
            max_v = min_v + 1.0
            self.spin_max.blockSignals(True)
            self.spin_max.setValue(max_v)
            self.spin_max.blockSignals(False)

        self.spin_sigma.setRange(min_v, max_v)
        self.slider.blockSignals(True)
        self.slider.setRange(
            int(min_v * self.slider_scale), int(max_v * self.slider_scale)
        )
        self.slider.setValue(int(self.spin_sigma.value() * self.slider_scale))
        self.slider.blockSignals(False)

        self.params_changed.emit()

    def _on_slider_moved(self, int_val):
        float_val = int_val / self.slider_scale
        self.spin_sigma.blockSignals(True)
        self.spin_sigma.setValue(float_val)
        self.spin_sigma.blockSignals(False)
        self.params_changed.emit()

    def _on_spin_sigma_changed(self, float_val):
        self.slider.blockSignals(True)
        self.slider.setValue(int(float_val * self.slider_scale))
        self.slider.blockSignals(False)
        self.params_changed.emit()

    def get_values(self):
        return self.spin_sigma.value(), self.spin_alpha.value()

# ==========================================
# 3. ГЛАВНОЕ ОКНО ПРИЛОЖЕНИЯ
# ==========================================
class RetinexTunerWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Retinex Parameter Tuner (PyQt5)")
        self.resize(1200, 750)

        self.raw_img  = None  # fix params img
        self.raw_img2 = None  # adaptive params img
        self.params   = None  # params of enhanced img

        self.update_timer = QTimer(self)
        self.update_timer.setSingleShot(True)
        self.update_timer.setInterval(50)
        self.update_timer.timeout.connect(self.process_image)

        self._init_ui()
        self._generate_test_image()

    def _init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)

        controls_layout = QVBoxLayout()

        btn_load = QPushButton("Открыть .npy файл")
        btn_load.setStyleSheet("padding: 8px; font-weight: bold;")
        btn_load.clicked.connect(self.load_npy)
        controls_layout.addWidget(btn_load)

        self.scale_controls = [
            ScaleControlWidget("Высокие частоты (Мелкие детали)", 0.5, 20.0, 4.0, 1.0),
            ScaleControlWidget("Средние частоты", 10.0, 150.0, 50.0, 1.0),
            ScaleControlWidget("Низкие частоты (Общий контраст)", 50.0, 500.0, 200.0, 1.0),
        ]

        for ctrl in self.scale_controls:
            ctrl.params_changed.connect(self.schedule_update)
            controls_layout.addWidget(ctrl)

        self.status_label = QLabel("Готово")
        controls_layout.addWidget(self.status_label)
        controls_layout.addStretch()

        images_layout = QHBoxLayout()

        self.lbl_orig = self._create_image_label("Оригинал")
        self.lbl_res = self._create_image_label("Результат Retinex")

        images_layout.addWidget(self.lbl_orig, stretch=1)
        images_layout.addWidget(self.lbl_res, stretch=1)

        main_layout.addLayout(controls_layout, stretch=1)
        main_layout.addLayout(images_layout, stretch=3)

    def _create_image_label(self, placeholder_text):
        lbl = QLabel(placeholder_text)
        lbl.setAlignment(Qt.AlignCenter)
        lbl.setStyleSheet("border: 1px solid #555; background-color: #1e1e1e; color: #aaa;")
        lbl.setMinimumSize(350, 350)
        return lbl

    def _generate_test_image(self):
        y, x = np.mgrid[0:512, 0:512].astype(np.float32)
        grad = (x + y) / 1024.0 * 200.0 + 10.0
        details = np.sin(x / 5.0) * np.cos(y / 5.0) * 15.0
        self.raw_img = np.maximum(1.0, grad + details).astype(np.float32)
        self._display_array(self.raw_img, self.lbl_orig)
        self.process_image()

    def load_npy(self):
        path, _ = QFileDialog.getOpenFileName(self, "Выберите NPY файл", "", "NumPy Files (*.npy)")
        if not path:
            return

        try:
            # mmap_mode='r' позволяет не грузить все 100 кадров в оперативную память, а мгновенно прочитать нужный
            data = np.load(path, mmap_mode="r")

            if data.ndim == 3:
                if data.shape[0] < 2:
                    self.status_label.setText(
                        f"Ошибка: в файле меньше 2 кадров {data.shape}"
                    )
                    return
                frame = data[1]  # второй кадр (индекс 1)
            elif data.ndim == 2:
                frame = data
            else:
                self.status_label.setText(f"Ошибка: неожиданная форма {data.shape}")
                return

            sigmas = [4, 100, 300]
            alphas = [3, 1, 1]

            raw_rtx  = compute_msr(frame.astype(np.float32), sigmas, alphas)
            self.raw_img2 = np.ascontiguousarray(raw_rtx, dtype=np.float32)
            self.raw_img  = np.ascontiguousarray(frame, dtype=np.float32)
            self._display_array(self.raw_img2, self.lbl_orig)
            self.process_image()
        except Exception as e:
            self.status_label.setText(f"Ошибка загрузки: {e}")

    def schedule_update(self):
        self.update_timer.start()

    def process_image(self):
        if self.raw_img is None:
            return

        sigmas = []
        alphas = []
        for ctrl in self.scale_controls:
            s, a = ctrl.get_values()
            sigmas.append(s)

            alphas.append(a)
        res         = compute_msr(self.raw_img, sigmas, alphas)
        self.params = evaluate_uint16(res.astype(np.uint16))
        self._display_array(res, self.lbl_res)
        self.status_label.setText(
                f"\nImage parameters: sharpness = {self.params["sharpness_lap"]}, contrast = {self.params["contrast_rms"]}, entropy = {self.params["entropy_16bit"]}"
                f"\n                  img_mean = {self.params["img_mean"]}, clipped = {self.params["clipped_%"]}, snr = {self.params["detail_tenengrad"]/(self.params["noise_est"]+1e-6)}"
            )

    def _display_array(self, arr_f32, label_widget):
        """Нормализует float32 массив в uint8 и выводит в QLabel."""
        if arr_f32 is None or arr_f32.size == 0:
            return

        # Заменяем NaN/Inf на 0, если они есть в исходном .npy
        clean_arr = np.nan_to_num(arr_f32, nan=0.0, posinf=0.0, neginf=0.0)

        vmin, vmax = np.percentile(clean_arr, (1, 99))
        if vmax - vmin < 1e-6:
            norm = np.zeros_like(clean_arr, dtype=np.uint8)
        else:
            norm = np.clip((clean_arr - vmin) / (vmax - vmin) * 255.0, 0, 255).astype(np.uint8)

        # Гарантируем непрерывный буфер в памяти
        norm = np.ascontiguousarray(norm)
        h, w = norm.shape
        bytes_per_line = norm.strides[0]

        qimg = QImage(norm.tobytes(), w, h, bytes_per_line, QImage.Format_Grayscale8)
        pixmap = QPixmap.fromImage(qimg)

        if pixmap.isNull():
            return

        target_size = label_widget.size()
        if target_size.width() > 0 and target_size.height() > 0:
            pixmap = pixmap.scaled(target_size, Qt.KeepAspectRatio, Qt.SmoothTransformation)

        label_widget.setPixmap(pixmap)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.raw_img2 is not None:
            self._display_array(self.raw_img2, self.lbl_orig)
            self.schedule_update()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = RetinexTunerWindow()
    window.show()
    sys.exit(app.exec_())
