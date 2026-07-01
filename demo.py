import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt

from models.unet_model import get_model
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

# =========================
# LOAD MODEL
# =========================
model = get_model()
model.load_state_dict(torch.load("best_model.pth", map_location="cpu"))
model.eval()

# =========================
# INPUT
# =========================
image_name = "clean50.jpg"

cloudy = cv2.imread(f"data/cloudy/{image_name}")
clean = cv2.imread(f"data/clean/{image_name}")

cloudy = cv2.cvtColor(cloudy, cv2.COLOR_BGR2RGB)
clean = cv2.cvtColor(clean, cv2.COLOR_BGR2RGB)

cloudy = cv2.resize(cloudy, (256, 256))
clean = cv2.resize(clean, (256, 256))

# =========================
# INPUT TENSOR
# =========================
input_tensor = torch.tensor(
    cloudy / 255.0,
    dtype=torch.float32
).permute(2, 0, 1).unsqueeze(0)

# =========================
# PREDICT (SIGMOID HERE)
# =========================
with torch.no_grad():
    output = model(input_tensor)
    output = torch.sigmoid(output)   # ✅ CORRECT PLACE

output = output.squeeze().permute(1, 2, 0).numpy()
output = np.clip(output, 0, 1)

# =========================
# METRICS
# =========================
clean_norm = clean.astype(np.float32) / 255.0

psnr = peak_signal_noise_ratio(clean_norm, output, data_range=1.0)
ssim = structural_similarity(clean_norm, output, channel_axis=2, data_range=1.0)

print("\n===== RESULTS =====")
print("PSNR:", psnr)
print("SSIM:", ssim)

# =========================
# SHOW
# =========================
plt.figure(figsize=(15,5))

plt.subplot(1,3,1)
plt.imshow(cloudy)
plt.title("Cloudy")

plt.subplot(1,3,2)
plt.imshow(output)
plt.title("Predicted")

plt.subplot(1,3,3)
plt.imshow(clean)
plt.title("Ground Truth")

plt.show()

# =========================
# SAVE
# =========================
plt.imsave("outputs/predictions/demo_output.png", output)

print("Saved demo_output.png")