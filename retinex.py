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

    return (clipped - p_low) / (p_high - p_low + 1e-12)

#######################################################################################

def gamma_correction(img, gamma):
    f     = img.astype(np.float32)
    gamma = np.pow(f, gamma)
    p_low, p_high = np.percentile(gamma, (0.1, 99.9))
    clipped       = np.clip(gamma, p_low, p_high)
    return        (clipped - p_low) / (p_high - p_low + 1e-12)

#######################################################################################

def sigmoid(img):
    f    = img.astype(np.float32)
    sigm = 1/(1+np.exp(-9*f+5))
    p_low, p_high = np.percentile(sigm, (0.1, 99.9))
    clipped       = np.clip(sigm, p_low, p_high)
    return        (clipped - p_low) / (p_high - p_low + 1e-12)

#######################################################################################

def leaky_relu(img, mode='weak', threshold=0.1):
    x = np.asarray(img, dtype=np.float32)

    if mode == 'weak':
        low_slope, high_slope = 1.0 / 3.0, 0.9 / 0.7
    elif mode == 'strong':
        low_slope, high_slope = 1.0 / 4.0, 3.0 / 2.0
    else:
        raise ValueError(f"Unknown mode: {mode!r}")

    out = np.where(
        x > threshold,
        high_slope * (x - threshold) + low_slope * threshold,
        low_slope * x,
    )

    p_low, p_high = np.percentile(out, (0.1, 99.9))
    clipped = np.clip(out, p_low, p_high)
    return (clipped - p_low) / (p_high - p_low + 1e-12)

#######################################################################################

if __name__ == "__main__":

    #f = np.load("D:/Work2/py/img/retinex/out.npy")
    f = np.load("D:/Work2/py/train/pcproblems.npy")

    raw = f[0]

    sigmas0 = [4, 100, 300]
    sigmas1 = [4, 100, 300]
    sigmas2 = [4, 100, 300]
    alphas0 = [1, 1, 1]
    alphas1 = [2, 1, 1]
    alphas2 = [4, 1, 1]

##################################

    time_start = time.time()

    float_img = raw.astype(np.float32)

    retinex0   = do_retinex(raw, sigmas0, alphas0)
    retinex1   = do_retinex(raw, sigmas0, alphas1)
    retinex2   = do_retinex(raw, sigmas0, alphas2)

    #relued0       = leaky_relu(retinex, 'weak')
    #gamma         = gamma_correction(relued0, 0.7)
    #sigmoided     = sigmoid(gamma)

    time_end = time.time()
    print(time_end-time_start)

##################################

    #clahe  = cv2.createCLAHE(clipLimit=1.1, tileGridSize=((2,2)))
    #clahed0 = clahe.apply((retinex * 65535).astype(np.uint16))
    #clahe  = cv2.createCLAHE(clipLimit=1.1, tileGridSize=((4,4)))
    #clahed1 = clahe.apply((retinex * 65535).astype(np.uint16))
    #clahe  = cv2.createCLAHE(clipLimit=1.1, tileGridSize=((6,6)))
    #clahed2 = clahe.apply((retinex * 65535).astype(np.uint16))
    #clahe  = cv2.createCLAHE(clipLimit=1.1, tileGridSize=((8,8)))
    #clahed3 = clahe.apply((retinex * 65535).astype(np.uint16))

########################################################

    fig = plt.figure(figsize = (15,10))

    ax1 = fig.add_subplot(2,2,1)
    ax1.imshow(raw, cmap='gray')

    ax1 = fig.add_subplot(2,2,2)
    ax1.imshow(retinex0, cmap='gray')

    ax1 = fig.add_subplot(2,2,3)
    ax1.imshow(retinex1, cmap='gray')

    ax1 = fig.add_subplot(2,2,4)
    ax1.imshow(retinex2, cmap='gray')

    fig.tight_layout()
    plt.show()

########################################################
