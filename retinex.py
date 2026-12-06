import cv2
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import time

#######################################################################################

def gaussian_kernel_1d(sigma, radius_factor=8.0):
    radius = max(1, int(radius_factor * sigma))
    x      = np.arange(-radius, radius + 1, dtype=np.int16)
    kernel = np.exp(-(x * x) / (2.0 * sigma * sigma))
    return kernel / kernel.sum()

def fast_gaussian_blur(img_f32, sigma, bordertype):
    h, w = img_f32.shape

    # ужимаем, чтоб не раздувать работу фильтра Гаусса
    if sigma > 30:
        scale            = max(1, int(round(sigma / 8.0)))
        small_w, small_h = max(1, w // scale), max(1, h // scale)
        small            = cv2.resize(img_f32, (small_w, small_h), interpolation=cv2.INTER_AREA)
        k                = gaussian_kernel_1d(sigma / scale)
        blurred_small    = cv2.sepFilter2D(small, -1, k, k, borderType=bordertype)
        return cv2.resize(blurred_small, (w, h), interpolation=cv2.INTER_LINEAR)

    k = gaussian_kernel_1d(sigma)
    return cv2.sepFilter2D(img_f32, -1, k, k, borderType=bordertype)

#######################################################################################

def radius_for_sigma(sigma):
    """Радиус Stack blur, эквивалентный по дисперсии 2D-Гауссу с данным sigma."""
    return max(1, int(round(-1.0 + np.sqrt(1.0 + 3.0 * sigma * sigma))))

def _stack_blur_along_axis(arr, radius, axis=-1):
    """1D Stack blur вдоль оси. arr: float ndarray любой размерности."""
    arr = np.asarray(arr, dtype=np.float64)
    if radius <= 0:
        return arr.copy()

    if axis != -1:
        arr = np.moveaxis(arr, axis, -1)

    r = radius
    n = arr.shape[-1]
    norm = float((r + 1) ** 2)

    # BORDER_REFLECT_101 (без дублирования крайнего пикселя) — как у cv2.GaussianBlur
    pad_width = [(0, 0)] * (arr.ndim - 1) + [(r, r)]
    padded = np.pad(arr, pad_width, mode='reflect')

    # Ядро (треугольное)
    k = np.arange(-r, r + 1)
    w = (r + 1 - np.abs(k)).astype(np.float64)

    out = np.empty_like(arr)

    # --- Инициализация: первое окно (центр в padded[r]) ---
    sum_w = (padded[..., :2*r + 1] * w).sum(axis=-1)   # взвешенная сумма
    Lsum  = padded[..., :r + 1].sum(axis=-1)            # левая половина + центр
    Rsum  = padded[..., r + 1:2*r + 1].sum(axis=-1)     # правая половина
    out[..., 0] = sum_w / norm

    # --- Скользящее обновление ---
    for c in range(n - 1):
        leaving      = padded[..., c]
        center_shift = padded[..., c + r + 1]
        new_pixel    = padded[..., c + 2*r + 1]

        sum_w = sum_w - Lsum + Rsum + new_pixel
        Lsum  = Lsum - leaving + center_shift
        Rsum  = Rsum - center_shift + new_pixel

        out[..., c + 1] = sum_w / norm

    if axis != -1:
        out = np.moveaxis(out, -1, axis)
    return out


def stack_blur_2d(img, radius):
    """2D Stack blur = 1D горизонтально, потом 1D вертикально."""
    temp = _stack_blur_along_axis(img, radius, axis=-1)  # по строкам
    return _stack_blur_along_axis(temp, radius, axis=0)  # по столбцам

#######################################################################################

if __name__ == "__main__":

    #f = np.load("D:/Work2/py/img/retinex/out.npy")
    f = np.load("D:/Work2/py/train/02.npy")

    raw = f[0]

    sigmas = [4, 50, 200]

##################################

    time_start = time.time()

    float_img = raw.astype(np.float32)

    blured0 = fast_gaussian_blur(float_img, sigmas[0], cv2.BORDER_REPLICATE)
    blured1 = fast_gaussian_blur(float_img, sigmas[1], cv2.BORDER_REPLICATE)
    blured2 = fast_gaussian_blur(float_img, sigmas[2], cv2.BORDER_REPLICATE)

    retinex0 = float_img - blured0
    retinex1 = float_img - blured1
    retinex2 = float_img - blured2

    retinex   = (retinex0 + retinex1 + retinex2)/3

    p_low, p_high = np.percentile(retinex, (0.1, 99.9))
    print(f"retinex: min = {np.min(retinex)}, max = {np.max(retinex)}")
    print(f"precentiles: low = {p_low}, high = {p_high}")
    clipped       = np.clip(retinex, p_low, p_high)
    retinex       = (clipped - p_low) / (p_high - p_low + 1e-12)

#   blured0 = fast_gaussian_blur(float_img, sigmas[0], cv2.BORDER_REFLECT)
#   blured1 = fast_gaussian_blur(float_img, sigmas[1], cv2.BORDER_REFLECT)
#   blured2 = fast_gaussian_blur(float_img, sigmas[2], cv2.BORDER_REFLECT)
#
#   retinex0 = float_img - blured0
#   retinex1 = float_img - blured1
#   retinex2 = float_img - blured2
#
#   retinex2   = (retinex0 + retinex1 + retinex2)/3
#
#   p_low, p_high = np.percentile(retinex2, (0.1, 99.9))
#   clipped       = np.clip(retinex2, p_low, p_high)
#   retinex2      = (clipped - p_low) / (p_high - p_low + 1e-12)

    time_end = time.time()
    print(time_end-time_start)

##################################

    clahe   = cv2.createCLAHE(clipLimit=1.5, tileGridSize=((4,4)))
    clahed = clahe.apply((retinex * 65535).astype(np.uint16))
    #clahed2 = clahe.apply((retinex2 * 65535).astype(np.uint16))

########################################################

    fig = plt.figure(figsize = (15,10))

    ax1 = fig.add_subplot(2,2,1)
    ax1.imshow(retinex0, cmap='gray')

    ax1 = fig.add_subplot(2,2,2)
    ax1.imshow(retinex1, cmap='gray')

    ax1 = fig.add_subplot(2,2,3)
    ax1.imshow(retinex2, cmap='gray')

    ax1 = fig.add_subplot(2,2,4)
    ax1.imshow(retinex, cmap='gray')

    fig.tight_layout()
    plt.show()

########################################################
