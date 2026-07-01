import os
import cv2
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image


class CloudDataset(Dataset):

    def __init__(self, cloudy_dir, clean_dir, augment=False):

        self.cloudy_dir = cloudy_dir
        self.clean_dir = clean_dir
        self.augment = augment

        self.cloudy_images = sorted(os.listdir(cloudy_dir))
        self.clean_images = sorted(os.listdir(clean_dir))

        # Color augmentation ONLY for cloudy image
        self.color_jitter = T.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2
        )

    def __len__(self):
        return len(self.cloudy_images)

    def __getitem__(self, idx):

        cloudy_path = os.path.join(
            self.cloudy_dir,
            self.cloudy_images[idx]
        )

        clean_path = os.path.join(
            self.clean_dir,
            self.clean_images[idx]
        )

        cloudy = cv2.imread(cloudy_path)
        clean = cv2.imread(clean_path)

        cloudy = cv2.cvtColor(cloudy, cv2.COLOR_BGR2RGB)
        clean = cv2.cvtColor(clean, cv2.COLOR_BGR2RGB)

        cloudy = cv2.resize(cloudy, (256, 256))
        clean = cv2.resize(clean, (256, 256))

        cloudy = Image.fromarray(cloudy)
        clean = Image.fromarray(clean)

        if self.augment:

            # Same random flip
            if torch.rand(1) < 0.5:
                cloudy = TF.hflip(cloudy)
                clean = TF.hflip(clean)

            # Same random rotation
            angle = float(torch.empty(1).uniform_(-10, 10))

            cloudy = TF.rotate(cloudy, angle)
            clean = TF.rotate(clean, angle)

            # ONLY cloudy gets color augmentation
            cloudy = self.color_jitter(cloudy)

        cloudy = TF.to_tensor(cloudy)
        clean = TF.to_tensor(clean)

        return cloudy, clean