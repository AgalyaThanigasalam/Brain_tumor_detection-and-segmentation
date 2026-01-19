import os
import shutil

# Paths (update if your folder names differ)
train_src = "dataset/segementation/brats20/train/BraTS2020_TrainingData"
val_src   = "dataset/segementation/brats20/val"

train_dst_images = "dataset/segementation/brats20/train/images"
train_dst_masks  = "dataset/segementation/brats20/train/masks"
val_dst_images   = "dataset/segementation/brats20/val/images"
val_dst_masks    = "dataset/segementation/brats20/val/masks"

# Function to create folder if not exists
def make_folder(path):
    if not os.path.exists(path):
        os.makedirs(path)

# Function to separate images and masks
def separate_images_masks(src, dst_images, dst_masks):
    make_folder(dst_images)
    make_folder(dst_masks)

    for item in os.listdir(src):
        item_path = os.path.join(src, item)
        if os.path.isfile(item_path):
            # Assuming masks have 'mask' in filename, adjust if needed
            if "mask" in item.lower():
                shutil.copy(item_path, dst_masks)
            else:
                shutil.copy(item_path, dst_images)
        # If there are subfolders, go inside
        elif os.path.isdir(item_path):
            for subitem in os.listdir(item_path):
                subitem_path = os.path.join(item_path, subitem)
                if os.path.isfile(subitem_path):
                    if "mask" in subitem.lower():
                        shutil.copy(subitem_path, dst_masks)
                    else:
                        shutil.copy(subitem_path, dst_images)

# Run for train and val
separate_images_masks(train_src, train_dst_images, train_dst_masks)
separate_images_masks(val_src, val_dst_images, val_dst_masks)

print("✅ Dataset organized into images/ and masks/ for train and val")
