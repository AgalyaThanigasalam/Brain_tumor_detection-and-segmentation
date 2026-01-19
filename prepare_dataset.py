import os
import nibabel as nib
import numpy as np
from PIL import Image
import shutil

# Paths
RAW_DATA_DIR = "dataset/segmentation/brats20"  # <-- put your raw BraTS train/val folders here
OUTPUT_DIR = "dataset/segmentation"

TRAIN_DIR = os.path.join(RAW_DATA_DIR, "train")
VAL_DIR = os.path.join(RAW_DATA_DIR, "val")

IMG_OUTPUT = os.path.join(OUTPUT_DIR, "images")
MASK_OUTPUT = os.path.join(OUTPUT_DIR, "masks")

# Make directories
for split in ["train", "val"]:
    os.makedirs(os.path.join(IMG_OUTPUT, split), exist_ok=True)
    os.makedirs(os.path.join(MASK_OUTPUT, split), exist_ok=True)

# Function to convert .nii.gz to 2D .png slices
def nii_to_png(input_dir, img_out_dir, mask_out_dir):
    cases = sorted(os.listdir(input_dir))
    for case in cases:
        case_path = os.path.join(input_dir, case)
        if not os.path.isdir(case_path):
            continue

        # MRI modalities: usually T1, T1ce, T2, FLAIR
        flair_path = os.path.join(case_path, "flair.nii.gz")  # example
        mask_path = os.path.join(case_path, "seg.nii.gz")     # example

        if not os.path.exists(flair_path) or not os.path.exists(mask_path):
            continue

        flair_img = nib.load(flair_path).get_fdata()
        mask_img = nib.load(mask_path).get_fdata()

        # Normalize image
        flair_img = ((flair_img - np.min(flair_img)) / (np.max(flair_img) - np.min(flair_img)) * 255).astype(np.uint8)
        mask_img = mask_img.astype(np.uint8)  # usually labels 0,1,2,4

        # Save slices
        for i in range(flair_img.shape[2]):
            img_slice = Image.fromarray(flair_img[:, :, i])
            mask_slice = Image.fromarray(mask_img[:, :, i])

            img_slice.save(os.path.join(img_out_dir, f"{case}_{i}.png"))
            mask_slice.save(os.path.join(mask_out_dir, f"{case}_{i}.png"))

# Run for train and val
print("Processing TRAIN dataset...")
nii_to_png(TRAIN_DIR, os.path.join(IMG_OUTPUT, "train"), os.path.join(MASK_OUTPUT, "train"))

print("Processing VAL dataset...")
nii_to_png(VAL_DIR, os.path.join(IMG_OUTPUT, "val"), os.path.join(MASK_OUTPUT, "val"))

print("✅ Dataset prepared successfully!")
