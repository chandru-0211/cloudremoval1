import os
import cv2
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

# =========================
# PATHS
# =========================
clean_folder = "data/clean"
pred_folder = "outputs/predictions"

image_names = sorted(os.listdir(clean_folder))[:5]

psnr_list = []
ssim_list = []

# Create output folder
os.makedirs("outputs/metrics", exist_ok=True)

# =========================
# PROCESS EACH IMAGE
# =========================
for img_name in image_names:

    clean_path = os.path.join(clean_folder, img_name)

    pred_name = img_name.replace(".jpg", "_output.png")
    pred_path = os.path.join(pred_folder, pred_name)

    gt = cv2.imread(clean_path)
    pred = cv2.imread(pred_path)

    if gt is None or pred is None:
        print("Missing:", img_name)
        continue

    # Resize
    gt = cv2.resize(gt, (256, 256))
    pred = cv2.resize(pred, (256, 256))

    # Convert BGR to RGB
    gt = cv2.cvtColor(gt, cv2.COLOR_BGR2RGB)
    pred = cv2.cvtColor(pred, cv2.COLOR_BGR2RGB)

    # Normalize to 0-1
    gt = gt.astype("float32") / 255.0
    pred = pred.astype("float32") / 255.0

    # Metrics
    psnr = peak_signal_noise_ratio(
        gt,
        pred,
        data_range=1.0
    )

    ssim = structural_similarity(
        gt,
        pred,
        channel_axis=2,
        data_range=1.0
    )

    psnr_list.append(psnr)
    ssim_list.append(ssim)

    print(f"\nImage: {img_name}")
    print(f"PSNR: {psnr:.4f}")
    print(f"SSIM: {ssim:.4f}")

# =========================
# FINAL AVERAGE
# =========================
if len(psnr_list) > 0:

    avg_psnr = sum(psnr_list) / len(psnr_list)
    avg_ssim = sum(ssim_list) / len(ssim_list)

    print("\n======================")
    print("FINAL AVERAGE RESULTS")
    print("======================")
    print(f"Avg PSNR: {avg_psnr:.4f}")
    print(f"Avg SSIM: {avg_ssim:.4f}")

    with open("outputs/metrics/final_results.txt", "w") as f:
        f.write("===== FINAL METRICS =====\n")
        f.write(f"Average PSNR: {avg_psnr:.4f}\n")
        f.write(f"Average SSIM: {avg_ssim:.4f}\n")

    print("\n✅ Saved results to outputs/metrics/final_results.txt")

else:
    print("❌ No valid prediction images found.")