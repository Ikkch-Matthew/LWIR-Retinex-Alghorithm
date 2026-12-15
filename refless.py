import numpy as np
import matplotlib.pyplot as plt
import cv2
import optuna
import pandas as pd
from pypiqe import piqe

#######################################################################################

def gaussian_kernel_1d(sigma, radius_factor=8.0):
    radius = max(1, int(radius_factor * sigma))
    x      = np.arange(-radius, radius + 1, dtype=np.int16)
    kernel = np.exp(-(x * x) / (2.0 * sigma * sigma))
    return kernel / kernel.sum()

def fast_gaussian_blur(img_f32, sigma, bordertype):
    h, w = img_f32.shape

    if sigma > 16.0:
        scale = max(2, int(sigma // 8))
        small_w, small_h = max(1, w // scale), max(1, h // scale)
        small = cv2.resize(img_f32, (small_w, small_h), interpolation=cv2.INTER_AREA)
        k                = gaussian_kernel_1d(sigma / scale)
        blurred_small    = cv2.sepFilter2D(small, -1, k, k, borderType=bordertype)
        return cv2.resize(blurred_small, (w, h), interpolation=cv2.INTER_LINEAR)

#   if sigma > 30:
#       scale            = max(1, int(round(sigma / 8.0)))
#       small_w, small_h = max(1, w // scale), max(1, h // scale)
#       small            = cv2.resize(img_f32, (small_w, small_h), interpolation=cv2.INTER_AREA)
#       k                = gaussian_kernel_1d(sigma / scale)
#       blurred_small    = cv2.sepFilter2D(small, -1, k, k, borderType=bordertype)
#       return cv2.resize(blurred_small, (w, h), interpolation=cv2.INTER_LINEAR)

    k = gaussian_kernel_1d(sigma)
    return cv2.sepFilter2D(img_f32, -1, k, k, borderType=bordertype)

def retinex(img, sigmas, alphas):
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
    retinex       = (clipped - p_low) / (p_high - p_low + 1e-12)

    return (retinex*65535).astype(np.uint16)

#######################################################################################

def gamma_correction(img, coef, gamma):
    f = img.astype(np.float32)
    return (coef*np.pow(f, gamma)).astype(np.uint16)

#######################################################################################

def evaluate_uint16(img, mode='PIQE'):
    if img.dtype != np.uint16:
        raise ValueError(f"Expected {img.dtype}")

    norm = img.astype(np.float64) / 65535.0

    laplacian_var = cv2.Laplacian(norm, cv2.CV_64F).var() * 1e4

    gx = cv2.Sobel(norm, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(norm, cv2.CV_64F, 0, 1, ksize=3)
    tenengrad = np.mean(gx**2 + gy**2) * 1e4

    rms_contrast = np.std(img)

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
    if mode == 'PIQE': pique_score, activity_mask, artifact_mask, noise_mask = piqe(img)

    return {
        "sharpness_lap": round(float(laplacian_var), 3),
        "detail_tenengrad": round(float(tenengrad), 3),
        "contrast_rms": round(float(rms_contrast), 1),
        "entropy_16bit": round(float(entropy), 3),
        "noise_est": round(float(sigma_noise), 3),
        "pique_score" : round(float(1/pique_score), 3),
        "clipped_%": round(float(clipped_pixels), 2)
    }

#######################################################################################

def top(raw, mode='PIQE'):

    SIGMA1_GRID = [2, 3, 4]
    SIGMA2_GRID = [35, 70, 100]
    SIGMA3_GRID = [250]
    COEF1_GRID  = [1, 2, 3, 4]
    COEF2_GRID  = [0.5, 1, 3]
    COEF3_GRID  = [0.5, 1, 3]

    search_space = {
        "s1": SIGMA1_GRID,
        "s2": SIGMA2_GRID,
        "s3": SIGMA3_GRID,
        "c1": COEF1_GRID,
        "c2": COEF2_GRID,
        "c3": COEF3_GRID
        }

    def objective(trial):
        sigmas = [
            trial.suggest_categorical("s1", SIGMA1_GRID),
            trial.suggest_categorical("s2", SIGMA2_GRID),
            trial.suggest_categorical("s3", SIGMA3_GRID),
        ]
        alphas = [
            trial.suggest_categorical("c1", COEF1_GRID),
            trial.suggest_categorical("c2", COEF2_GRID),
            trial.suggest_categorical("c3", COEF3_GRID),
        ]

        res_uint16 = retinex(raw, sigmas, alphas)
        m          = evaluate_uint16(res_uint16, mode)


        for k, v in m.items():
            trial.set_user_attr(k, v)

        return m["detail_tenengrad"]

    #lap, ten, rms, entropy, noise, clip = evaluate_uint16(rtx)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.GridSampler(search_space))

    n_total = np.prod([len(v) for v in search_space.values()])
    study.optimize(objective, n_trials=int(n_total), n_jobs=-1, show_progress_bar=True)

    df_raw = study.trials_dataframe()
    df_raw.to_pickle("msr_grid_1536.pkl")

    df = pd.read_pickle("msr_grid_1536.pkl")

    df = df.rename(columns=lambda c: c.replace("user_attrs_", "").replace("params_", ""))

    valid = df[df["clipped_%"] <= 2.0].copy()

    valid["snr_detail"] = valid["detail_tenengrad"] / (valid["noise_est"] + 1e-6)

    for col in ["snr_detail", "entropy_16bit", "contrast_rms", "sharpness_lap", "pique_score"]:
        c_min, c_max = valid[col].min(), valid[col].max()
        valid[f"{col}_norm"] = (valid[col] - c_min) / (c_max - c_min + 1e-9)

    w_snr       = 0.45
    w_entropy   = 0.30
    w_contrast  = 0.25
    w_pique     = 0.0

    if mode == 'PIQE':
        w_snr       = 0.35
        w_entropy   = 0.25
        w_contrast  = 0.25
        w_pique     = 0.15

    valid["custom_score"] = (
        w_snr * valid["snr_detail_norm"] +
        w_entropy * valid["entropy_16bit_norm"] +
        w_contrast * valid["contrast_rms_norm"] +
        w_pique * valid["pique_score_norm"]
    )

    top5 = valid.sort_values(by="custom_score", ascending=False).head(5)
    print(top5[["s1", "s2", "s3", "c1", "c2", "c3", "custom_score", "snr_detail", "entropy_16bit", "contrast_rms", "clipped_%", "pique_score"]])

    importances = optuna.importance.get_param_importances(
        study,
        evaluator=optuna.importance.PedAnovaImportanceEvaluator(),
        target=lambda t: valid.loc[t.number, "custom_score"] if t.number in valid.index else -1.0
    )

    print("\nBenefit of each turner:")
    for param, imp in importances.items():
        print(f"  {param}: {imp * 100:.1f}%")

    print("\nHow change Score with turning s1:")
    print(valid.groupby("s1")[["custom_score", "snr_detail", "noise_est", "entropy_16bit", "pique_score"]].mean())

    valid["c2_ratio"] = (valid["c2"] / valid["c1"]).round(3)
    valid["c3_ratio"] = (valid["c3"] / valid["c1"]).round(3)

    unique_valid = (
        valid.sort_values(by="custom_score", ascending=False)
        .drop_duplicates(subset=["s1", "s2", "s3", "c2_ratio", "c3_ratio"])
    )

    top1_unique = unique_valid.head(1)

    for idx, (_, row) in enumerate(top1_unique.iterrows(), start=1):
        sigmas = [int(row["s1"]), int(row["s2"]), int(row["s3"])]
        coefs  = [row["c1"], row["c2"], row["c3"]]

    return sigmas, coefs


#   fig, axes = plt.subplots(2, 3, figsize=(18, 10))
#   axes = axes.ravel()
#
#   axes[0].imshow(raw, cmap="gray", vmin=raw.min(), vmax=raw.max())
#   axes[0].set_title(f"RAW (min={raw.min()}, max={raw.max()})", fontsize=12, fontweight="bold")
#   axes[0].axis("off")
#
#   for idx, (_, row) in enumerate(top5_unique.iterrows(), start=1):
#       sigmas = [int(row["s1"]), int(row["s2"]), int(row["s3"])]
#       coefs  = [row["c1"], row["c2"], row["c3"]]
#
#       res_u16 = retinex(raw, sigmas, coefs)
#
#       axes[idx].imshow(res_u16, cmap="gray", vmin=0, vmax=65535)
#
#       title = (
#           f"TOP-{idx} | Score: {row['custom_score']:.3f}\n"
#           f"s={sigmas}, c={[round(x, 1) for x in coefs]}\n"
#           f"SNR={row['snr_detail']:.2f} | Ent={row['entropy_16bit']:.2f} | RMS={row['contrast_rms']:.0f} | PIQUE={row['pique_score']:.2f}"
#       )
#       axes[idx].set_title(title, fontsize=10)
#       axes[idx].axis("off")
#
#   plt.tight_layout()
#   plt.show()

#######################################################################################

if __name__ == "__main__":

    paths = ["07",                           #1
             "11",                           #2
             "13",                           #3
             "14",                           #4
             "15",                           #5
             "16",                           #6
             "pcproblems",                   #7
             "batareya_window",              #8
             "talking",                      #9
             "harry_table",                  #10
             "vm1765-r2-building_close",     #11
             "vm1765-r2-building",           #12
             "forest_and_sky",               #13
             "batareya",                     #14
             "vm1765-r2-building-side"]      #15

    for path in paths:
        f          = np.load(f"/opt/hdd/img/train/{path}.npy")
        f          = f[1]
        parameters = []

        sigmas, alphas = top(f, 'NORMAL')
        parameters = np.append(parameters, sigmas)
        parameters = np.append(parameters, alphas)

        sigmas, alphas = top(f, 'PIQE')
        parameters = np.append(parameters, sigmas)
        parameters = np.append(parameters, alphas)

        parameters = np.append(parameters, [4, 100, 250])
        parameters = np.append(parameters, [1, 1, 1])

        np.save(f"/opt/hdd/img/retinex/rtx/param_{path}", parameters)

