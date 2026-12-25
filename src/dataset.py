import os
import sys
import glob
from PIL import Image
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs import config as cfg

MONET_FILENAMES = sorted(glob.glob(os.path.join(cfg.DATA_DIR, "monet_jpg", "*.jpg")))
print("Monet Image Files:", len(MONET_FILENAMES))

PHOTO_FILENAMES = sorted(glob.glob(os.path.join(cfg.DATA_DIR, "photo_jpg", "*.jpg")))
print("Photo Image Files:", len(PHOTO_FILENAMES))

IMAGE_SIZE = (cfg.IMG_SIZE, cfg.IMG_SIZE)

# Training transform: standard CycleGAN random jitter (286 -> 256 crop + horizontal flip)
train_transform = T.Compose([
    T.Resize((286, 286), interpolation=T.InterpolationMode.BICUBIC),
    T.RandomCrop(IMAGE_SIZE),
    T.RandomHorizontalFlip(p=0.5),
    T.ToTensor(),
    T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])

# Evaluation transform: deterministic resize (no random crop/flip during MiFID evaluation)
eval_transform = T.Compose([
    T.Resize(IMAGE_SIZE, interpolation=T.InterpolationMode.BICUBIC),
    T.ToTensor(),
    T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])


class ImageDataset(Dataset):
    def __init__(self, filenames, transform=None):
        self.filenames = filenames
        self.transform = transform

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        image = Image.open(self.filenames[idx]).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image


def load_dataset(filenames, batch_size=1, shuffle=True, is_train=True):
    dataset = ImageDataset(
        filenames,
        transform=train_transform if is_train else eval_transform,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=cfg.PIN_MEMORY,
    )


# Training DataLoaders (with random crop & horizontal flip)
monet_ds = load_dataset(MONET_FILENAMES, batch_size=cfg.BATCH_SIZE, shuffle=True, is_train=True)
photo_ds = load_dataset(PHOTO_FILENAMES, batch_size=cfg.BATCH_SIZE, shuffle=True, is_train=True)

# Deterministic DataLoaders for evaluate.py (ensures exact, reproducible MiFID)
monet_eval_ds = load_dataset(MONET_FILENAMES, batch_size=8, shuffle=False, is_train=False)
photo_eval_ds = load_dataset(PHOTO_FILENAMES, batch_size=8, shuffle=False, is_train=False)

example_monet = next(iter(monet_eval_ds))
example_photo = next(iter(photo_eval_ds))


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    photo_img = (example_photo[0] * 0.5 + 0.5).permute(1, 2, 0).cpu().numpy()
    monet_img = (example_monet[0] * 0.5 + 0.5).permute(1, 2, 0).cpu().numpy()

    plt.subplot(121)
    plt.title("Photo")
    plt.imshow(photo_img)

    plt.subplot(122)
    plt.title("Monet")
    plt.imshow(monet_img)
    plt.show()
