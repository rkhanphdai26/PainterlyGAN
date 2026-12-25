"""Visualize our Monet-esque photos and compute MiFID score"""

import os
import sys
import itertools
import numpy as np
import matplotlib.pyplot as plt
import torch
from torchmetrics.image.mifid import MemorizationInformedFrechetInceptionDistance

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs import config as cfg
from src.dataset import photo_ds, monet_ds
from src.models import UNetGenerator, ResNetGenerator


def visualize_results(monet_generator, device, save_fig_path: str = None):
    _, ax = plt.subplots(5, 2, figsize=(12, 12))

    with torch.no_grad():
        for i, img in enumerate(itertools.islice(photo_ds, 5)):
            img_gpu = img.to(device)
            prediction = monet_generator(img_gpu).cpu()

            pred_np = (prediction[0] * 127.5 + 127.5).clamp(0, 255).permute(1, 2, 0).numpy().astype(np.uint8)
            img_np = (img[0] * 127.5 + 127.5).clamp(0, 255).permute(1, 2, 0).numpy().astype(np.uint8)

            ax[i, 0].imshow(img_np)
            ax[i, 1].imshow(pred_np)
            ax[i, 0].set_title("Input Photo")
            ax[i, 1].set_title(f"Monet-esque ({cfg.MODEL_TYPE})")
            ax[i, 0].axis("off")
            ax[i, 1].axis("off")

    plt.tight_layout()
    if save_fig_path:
        plt.savefig(save_fig_path, dpi=300)
        print(f"Saved visual grid to: {save_fig_path}")
    plt.show()


def compute_mifid(monet_generator, device):
    print(f"Computing MiFID score for [{cfg.MODEL_TYPE}] across the dataset...")
    mifid = MemorizationInformedFrechetInceptionDistance(feature=2048).to(device)

    with torch.no_grad():
        # 1. Feed all 300 real Monet paintings (convert [-1, 1] float -> [0, 255] uint8)
        for real_monet in monet_ds:
            real_uint8 = (real_monet * 127.5 + 127.5).clamp(0, 255).to(torch.uint8).to(device)
            mifid.update(real_uint8, real=True)

        # 2. Generate Monet paintings from all photos and feed to MiFID
        for photo in photo_ds:
            fake_monet = monet_generator(photo.to(device))
            fake_uint8 = (fake_monet * 127.5 + 127.5).clamp(0, 255).to(torch.uint8)
            mifid.update(fake_uint8, real=False)

    score = mifid.compute().item()
    print(f"\n==========================================")
    print(f"Model: {cfg.MODEL_TYPE} | MiFID Score: {score:.4f}")
    print(f"==========================================\n")
    return score


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = os.path.join(cfg.EXP_DIR, "monet_generator.pth")

    # Automatically instantiate the generator matching cfg.MODEL_TYPE
    if cfg.MODEL_TYPE == "resnet9":
        monet_generator = ResNetGenerator(num_residual_blocks=9).to(device)
    else:
        monet_generator = UNetGenerator().to(device)

    monet_generator.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    monet_generator.eval()

    # 1. Save visual comparison grid
    out_img = os.path.join(cfg.EXP_DIR, "visual_comparison.png")
    visualize_results(monet_generator, device, out_img)

    # 2. Compute and print MiFID score
    compute_mifid(monet_generator, device)
