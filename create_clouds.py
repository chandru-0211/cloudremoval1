import cv2
import numpy as np
import os
import random

def add_clouds(image, num_clouds=4):

    h, w, _ = image.shape

    overlay = image.copy()

    for _ in range(num_clouds):

        # Random cloud position
        x = random.randint(0, w - 1)
        y = random.randint(0, h - 1)

        # Moderate cloud size
        radius = random.randint(10, 25)

        cloud = np.zeros((h, w, 3), dtype=np.uint8)

        # White cloud patch
        cv2.circle(
            cloud,
            (x, y),
            radius,
            (255, 255, 255),
            -1
        )

        # Smooth cloud edges
        cloud = cv2.GaussianBlur(
            cloud,
            (31, 31),
            0
        )

        # Moderate transparency
        alpha = random.uniform(0.15, 0.30)

        overlay = cv2.addWeighted(
            overlay,
            1.0,
            cloud,
            alpha,
            0
        )

    return overlay


input_folder = "data/clean"
output_folder = "data/cloudy"

os.makedirs(output_folder, exist_ok=True)

for filename in os.listdir(input_folder):

    if filename.lower().endswith(
        (".png", ".jpg", ".jpeg")
    ):

        img_path = os.path.join(
            input_folder,
            filename
        )

        image = cv2.imread(img_path)

        if image is None:
            continue

        cloudy_image = add_clouds(image)

        save_path = os.path.join(
            output_folder,
            filename
        )

        cv2.imwrite(
            save_path,
            cloudy_image
        )

        print(f"Saved: {save_path}")

print("\nAll cloudy images created successfully!")

