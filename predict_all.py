import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt

from models.unet_model import get_model

# =========================
# LOAD MODEL
# =========================
model = get_model()
model.load_state_dict(torch.load("best_model.pth", map_location="cpu"))
model.eval()

# =========================
# OUTPUT FOLDER
# =========================
os.makedirs("outputs/predictions", exist_ok=True)

# Process ALL images
image_names = sorted(os.listdir("data/clean"))

# =========================
# PREDICT
# =========================
for img_name in image_names:

    cloudy_path = os.path.join("data", "cloudy", img_name)

    image = cv2.imread(cloudy_path)

    if image is None:
        print("Missing:", cloudy_path)
        continue

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (256, 256))

    tensor = torch.tensor(
        image / 255.0,
        dtype=torch.float32
    ).permute(2, 0, 1).unsqueeze(0)

    with torch.no_grad():
        output = model(tensor)
        output = torch.sigmoid(output)

    output = output.squeeze().permute(1, 2, 0).cpu().numpy()
    output = np.clip(output, 0, 1)

    # =========================
    # DEBUG
    # =========================
    print(f"\nImage: {img_name}")
    print("Output Min:", output.min())
    print("Output Max:", output.max())

    out_name = img_name.replace(".jpg", "_output.png")

    plt.imsave(
        os.path.join("outputs", "predictions", out_name),
        output
    )

    print("Saved:", out_name)

print("\nALL DONE ✅")