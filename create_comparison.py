import os
import cv2
import matplotlib.pyplot as plt

os.makedirs("outputs/comparison", exist_ok=True)

image_names = sorted(os.listdir("data/clean"))[:5]

for img_name in image_names:

    cloudy = cv2.imread(f"data/cloudy/{img_name}")
    clean = cv2.imread(f"data/clean/{img_name}")
    output = cv2.imread(f"outputs/predictions/{img_name.replace('.jpg','_output.png')}")

    if cloudy is None or clean is None or output is None:
        print("Missing:", img_name)
        continue

    cloudy = cv2.cvtColor(cloudy, cv2.COLOR_BGR2RGB)
    clean = cv2.cvtColor(clean, cv2.COLOR_BGR2RGB)
    output = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)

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

    plt.savefig(f"outputs/comparison/{img_name}_comp.png")
    plt.close()

print("COMPARISONS DONE ✅")