import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from unet_model import UNet
import torch.nn as nn

IMAGE_DIR = "dataset/segmentation/train/images"
MASK_DIR  = "dataset/segmentation/train/masks"

class BrainDataset(Dataset):
    def __init__(self):
        self.images = os.listdir(IMAGE_DIR)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]

        img = cv2.imread(os.path.join(IMAGE_DIR, img_name), 0)
        mask = cv2.imread(os.path.join(MASK_DIR, img_name), 0)

        img = cv2.resize(img, (256, 256)) / 255.0
        mask = cv2.resize(mask, (256, 256)) / 255.0

        img = torch.tensor(img).unsqueeze(0).float()
        mask = torch.tensor(mask).unsqueeze(0).float()

        return img, mask

dataset = BrainDataset()
loader = DataLoader(dataset, batch_size=4, shuffle=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = UNet().to(device)
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

print("🚀 Training started...")

for epoch in range(10):   # increase later (30–50)
    total_loss = 0
    for img, mask in loader:
        img, mask = img.to(device), mask.to(device)
        pred = model(img)
        loss = criterion(pred, mask)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"Epoch {epoch+1}/10 | Loss: {total_loss:.4f}")

torch.save(model.state_dict(), "unet_brain.pth")
print("✅ Model saved as unet_brain.pth")
