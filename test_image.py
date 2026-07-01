import cv2
import matplotlib.pyplot as plt

# Read image
image = cv2.imread("data/cloudy/clean1.png")

# Check image
if image is None:
    print("Image not found.")
    exit()

# Convert BGR to RGB
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Print shape
print("Image Shape:", image.shape)

# Display image
plt.imshow(image)
plt.title("Cloudy Satellite Image")
plt.axis("off")

plt.savefig("outputs/comparison/test_output.png")

plt.show()