import os
import shutil

# Change this path to your EuroSAT folder path
source_path = r"C:\Users\Chandru S\Downloads\archive\EuroSAT"

# Output folder
destination_path = "data/clean"

# Create output folder
os.makedirs(destination_path, exist_ok=True)

count = 1

# Loop through each category folder
for folder in os.listdir(source_path):

    folder_path = os.path.join(source_path, folder)

    # Check whether it is a folder
    if os.path.isdir(folder_path):

        images = os.listdir(folder_path)

        # Take only first 100 images
        for image in images[:100]:

            source_image = os.path.join(folder_path, image)

            destination_image = os.path.join(
                destination_path,
                f"clean{count}.jpg"
            )

            shutil.copy(source_image, destination_image)

            print(f"Copied: clean{count}.jpg")

            count += 1

print(f"\nFinished! Total images copied: {count - 1}")