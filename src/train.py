import os
import sys
import itertools
import torch
import matplotlib.pyplot as plt

# Allow importing from the parent folder (D:\monet-gan)
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.cyclegan import CycleGan
from src.losses import discriminator_loss, generator_loss, calc_cycle_loss, identity_loss
from src.models import UNetGenerator, ResNetGenerator, PatchGANDiscriminator
from src.dataset import example_photo, monet_ds, photo_ds
from configs import config as cfg


def get_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("Device:", torch.cuda.get_device_name(0))
    else:
        device = torch.device("cpu")
        print("Device: CPU")

    print("Number of GPUs:", torch.cuda.device_count())
    print("PyTorch version:", torch.__version__)
    return device


def get_generator(model_type: str):
    if model_type == "resnet9":
        print("Using 9-Block ResNet Generator (Lugo-Torres et al. architecture)")
        return ResNetGenerator(num_residual_blocks=9)
    print("Using U-Net Generator (Baseline 1)")
    return UNetGenerator()


if __name__ == "__main__":
    device = get_device()
    print("Data directory:", cfg.DATA_DIR)
    print("Experiment directory:", cfg.EXP_DIR)

    # 1. Instantiate all 4 CycleGAN networks and move them to your RTX 5060 GPU
    monet_generator = get_generator(cfg.MODEL_TYPE).to(device)
    photo_generator = get_generator(cfg.MODEL_TYPE).to(device)

    monet_discriminator = PatchGANDiscriminator().to(device)
    photo_discriminator = PatchGANDiscriminator().to(device)

    # 2. Initialize separate Adam optimizers (beta1=0.5, beta2=0.999)
    monet_generator_optimizer = torch.optim.Adam(monet_generator.parameters(), lr=cfg.LR, betas=(0.5, 0.999))
    photo_generator_optimizer = torch.optim.Adam(photo_generator.parameters(), lr=cfg.LR, betas=(0.5, 0.999))

    monet_discriminator_optimizer = torch.optim.Adam(monet_discriminator.parameters(), lr=cfg.LR, betas=(0.5, 0.999))
    photo_discriminator_optimizer = torch.optim.Adam(photo_discriminator.parameters(), lr=cfg.LR, betas=(0.5, 0.999))

    # Linear LR decay over the second half of training (matches Lugo-Torres et al. / CycleGAN paper)
    decay_start = cfg.EPOCHS // 2
    lr_lambda = lambda epoch: 1.0 - max(0, epoch - decay_start) / float(cfg.EPOCHS - decay_start + 1)

    schedulers = [
        torch.optim.lr_scheduler.LambdaLR(monet_generator_optimizer, lr_lambda=lr_lambda),
        torch.optim.lr_scheduler.LambdaLR(photo_generator_optimizer, lr_lambda=lr_lambda),
        torch.optim.lr_scheduler.LambdaLR(monet_discriminator_optimizer, lr_lambda=lr_lambda),
        torch.optim.lr_scheduler.LambdaLR(photo_discriminator_optimizer, lr_lambda=lr_lambda),
    ]

    # 3. Compile CycleGAN model
    cycle_gan_model = CycleGan(
        monet_generator,
        photo_generator,
        monet_discriminator,
        photo_discriminator,
    )

    cycle_gan_model.compile(
        m_gen_optimizer=monet_generator_optimizer,
        p_gen_optimizer=photo_generator_optimizer,
        m_disc_optimizer=monet_discriminator_optimizer,
        p_disc_optimizer=photo_discriminator_optimizer,
        gen_loss_fn=generator_loss,
        disc_loss_fn=discriminator_loss,
        cycle_loss_fn=calc_cycle_loss,
        identity_loss_fn=identity_loss,
    )

    # 4. Save untrained sanity-check image
    os.makedirs(cfg.EXP_DIR, exist_ok=True)
    monet_generator.eval()
    with torch.no_grad():
        to_monet = monet_generator(example_photo.to(device))

    orig_img = (example_photo[0] * 0.5 + 0.5).permute(1, 2, 0).cpu().numpy()
    fake_img = (to_monet[0] * 0.5 + 0.5).permute(1, 2, 0).cpu().numpy()

    plt.figure(figsize=(8, 4))
    plt.subplot(1, 2, 1)
    plt.title("Original Photo")
    plt.imshow(orig_img)
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.title("Monet-esque (Untrained)")
    plt.imshow(fake_img)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(cfg.EXP_DIR, "untrained_check.png"))
    plt.close()

    # 5. Main Training Loop (cycles through all 300 Monet images across all 7,038 photos per epoch)
    monet_generator.train()
    photo_generator.train()
    total_steps = len(photo_ds)

    for epoch in range(1, cfg.EPOCHS + 1):
        for step, (real_monet, real_photo) in enumerate(zip(itertools.cycle(monet_ds), photo_ds), start=1):
            losses = cycle_gan_model.train_step((real_monet.to(device), real_photo.to(device)))

            if step % 1000 == 0 or step == total_steps:
                print(
                    f"Epoch {epoch}/{cfg.EPOCHS} [Step {step}/{total_steps}] | "
                    f"M_Gen: {losses['monet_gen_loss']:.2f} | M_Disc: {losses['monet_disc_loss']:.2f}"
                )

        for scheduler in schedulers:
            scheduler.step()

        current_lr = monet_generator_optimizer.param_groups[0]["lr"]
        print(f"--- Finished Epoch {epoch}/{cfg.EPOCHS} | Current LR: {current_lr:.6f} ---")

        # Save intermediate checkpoint every 5 epochs for paper convergence curves
        if epoch % 2 == 0:
            torch.save(
                monet_generator.state_dict(),
                os.path.join(cfg.EXP_DIR, f"monet_generator_epoch_{epoch}.pth"),
            )

    # Save final trained generator
    torch.save(monet_generator.state_dict(), os.path.join(cfg.EXP_DIR, "monet_generator.pth"))
    print(f"Training complete! Saved final weights to {cfg.EXP_DIR}/monet_generator.pth")
