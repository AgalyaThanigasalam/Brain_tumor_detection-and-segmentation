from backend.segmentation.dataset import BrainTumorSegDataset
from torch.utils.data import DataLoader
import torchvision.transforms as transforms

train_images = "dataset/segementation/images/train"
train_masks  = "dataset/segementation/masks/train"

transform = transforms.Compose([transforms.ToTensor()])

train_dataset = BrainTumorSegDataset(train_images, train_masks, transform)
train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)

for imgs, masks in train_loader:
    print("Image batch shape:", imgs.shape)
    print("Mask batch shape:", masks.shape)
    break
