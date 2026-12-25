"""Define loss functions using Least Squares GAN (LSGAN) as in Zhu et al. & Lugo-Torres et al."""
import torch
import torch.nn as nn

# Least Squares GAN loss (MSELoss replaces BCEWithLogitsLoss to prevent vanishing gradients)
lsgan_loss = nn.MSELoss()


def discriminator_loss(real: torch.Tensor, generated: torch.Tensor) -> torch.Tensor:
    """
    Computes LSGAN PatchGAN Discriminator loss:
    - Real images should output 1.0
    - Generated (fake) images should output 0.0
    """
    real_loss = lsgan_loss(real, torch.ones_like(real))
    generated_loss = lsgan_loss(generated, torch.zeros_like(generated))

    total_disc_loss = real_loss + generated_loss
    return total_disc_loss * 0.5


def generator_loss(generated: torch.Tensor) -> torch.Tensor:
    """
    Computes adversarial LSGAN Generator loss:
    - Wants the Discriminator to output 1.0 for generated (fake) images.
    """
    return lsgan_loss(generated, torch.ones_like(generated))


def calc_cycle_loss(real_image: torch.Tensor, cycled_image: torch.Tensor, LAMBDA: float) -> torch.Tensor:
    """
    Computes Cycle-Consistency L1 loss (scaled by LAMBDA = 10.0).
    """
    loss1 = torch.mean(torch.abs(real_image - cycled_image))
    return LAMBDA * loss1


def identity_loss(real_image: torch.Tensor, same_image: torch.Tensor, LAMBDA: float) -> torch.Tensor:
    """
    Computes Identity L1 loss (scaled by 0.5 * LAMBDA = 5.0).
    """
    loss = torch.mean(torch.abs(real_image - same_image))
    return LAMBDA * 0.5 * loss
