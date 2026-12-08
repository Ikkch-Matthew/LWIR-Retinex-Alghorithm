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

if __name__ == "__main__":

    #f = np.load("D:/Work2/py/img/retinex/out.npy")
    f = np.load("D:/Work2/py/train/07.npy")

    raw = f[0]

    sigmas = [4, 100, 200]
    alphas = [2, 1, 1]

##################################

    time_start = time.time()

    float_img = raw.astype(np.float32)

    blured0 = fast_gaussian_blur(float_img, sigmas[0], cv2.BORDER_REPLICATE)
    blured1 = fast_gaussian_blur(float_img, sigmas[1], cv2.BORDER_REPLICATE)
    blured2 = fast_gaussian_blur(float_img, sigmas[2], cv2.BORDER_REPLICATE)

    retinex0 = float_img - blured0
    retinex1 = float_img - blured1
    retinex2 = float_img - blured2

    retinex   = (alphas[0]*retinex0 + alphas[1]*retinex1 + alphas[2]*retinex2)/3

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

    clahe  = cv2.createCLAHE(clipLimit=1.5, tileGridSize=((4,4)))
    clahed = clahe.apply((retinex * 65535).astype(np.uint16))
    #clahed2 = clahe.apply((retinex2 * 65535).astype(np.uint16))

########################################################

    fig = plt.figure(figsize = (15,10))

    ax1 = fig.add_subplot(1,1,1)
    ax1.imshow(retinex, cmap='gray')

    #ax1 = fig.add_subplot(1,2,2)
    #ax1.imshow(clahed, cmap='gray')

    #ax1 = fig.add_subplot(2,2,3)
    #ax1.imshow(retinex2, cmap='gray')

    #ax1 = fig.add_subplot(2,2,4)
    #ax1.imshow(retinex, cmap='gray')

    fig.tight_layout()
    plt.show()

########################################################
