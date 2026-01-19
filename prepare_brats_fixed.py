import os
import nibabel as nib
import numpy as np
from PIL import Image

# Base paths
BRATS_BASE = "dataset/segementation/brats20"
OUTPUT_BASE = "dataset/segementation"

TRAIN_DIR = os.path.join(BRATS_BASE, "train/BraTS2020_TrainingData")
VAL_DIR = os.path.join(BRATS_BASE, "val")

IMG_OUTPUT = os.path.join(OUTPUT_BASE, "images")
MASK_OUTPUT = os.path.join(OUTPUT_BASE, "masks")

os.makedirs(os.path.join(IMG_OUTPUT, "train"), exist_ok=True)
os.makedirs(os.path.join(IMG_OUTPUT, "val"), exist_ok=True)
os.makedirs(os.path.join(MASK_OUTPUT, "train"), exist_ok=True)
os.makedirs(os.path.join(MASK_OUTPUT, "val"), exist_ok=True)

def nii_to_png(input_dir, img_output_dir, mask_output_dir):
    cases = sorted(os.listdir(input_dir))
    for case in cases:
        case_path = os.path.join(input_dir, case)
        if not os.path.isdir(case_path):
            continue
        # Assuming FLAIR is named *_flair.nii or *_t1.nii etc. Adjust if needed
        flair_path = [os.path.join(case_path, f) for f in os.listdir(case_path) if "flair" in f.lower()]
        mask_path = [os.path.join(case_path, f) for f in os.listdir(case_path) if "seg" in f.lower()]

        if not flair_path or not mask_path:
            continue

        flair_nii = nib.load(flair_path[0])
        mask_nii = nib.load(mask_path[0])

        flair_data = np.array(flair_nii.dataobj)
        mask_data = np.array(mask_nii.dataobj)

        for i in range(flair_data.shape[2]):
            img_slice = Image.fromarray(flair_data[:, :, i])
            mask_slice = Image.fromarray(mask_data[:, :, i])

            img_slice = img_slice.convert("L")
            mask_slice = mask_slice.convert("L")

            img_slice.save(os.path.join(img_output_dir, f"{case}_{i}.png"))
            mask_slice.save(os.path.join(mask_output_dir, f"{case}_{i}.png"))

print("Processing TRAIN dataset...")
nii_to_png(TRAIN_DIR, os.path.join(IMG_OUTPUT, "train"), os.path.join(MASK_OUTPUT, "train"))

print("Processing VAL dataset...")
nii_to_png(VAL_DIR, os.path.join(IMG_OUTPUT, "val"), os.path.join(MASK_OUTPUT, "val"))

print("✅ Dataset organized into images/ and masks/ for train and val")
