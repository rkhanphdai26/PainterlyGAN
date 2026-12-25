"""Build the CycleGAN model with a 50-image Replay Buffer and Tensor Core AMP acceleration."""

import random
import torch
import torch.nn as nn


class ImagePool:
    """
    50-image history buffer that stores previously generated images and feeds a mix
    of current and historical fake images to the discriminator (stabilizes training).
    """
    def __init__(self, pool_size: int = 50):
        self.pool_size = pool_size
        self.images = []

    def query(self, images: torch.Tensor) -> torch.Tensor:
        if self.pool_size == 0:
            return images

        return_images = []
        for image in images:
            image = torch.unsqueeze(image.data, 0)
            if len(self.images) < self.pool_size:
                self.images.append(image.cpu())
                return_images.append(image)
            else:
                if random.uniform(0, 1) > 0.5:
                    random_id = random.randint(0, self.pool_size - 1)
                    tmp = self.images[random_id].clone().to(image.device)
                    self.images[random_id] = image.cpu()
                    return_images.append(tmp)
                else:
                    return_images.append(image)

        return torch.cat(return_images, 0)


class CycleGan(nn.Module):
    """
    Encapsulates all 4 networks (2 Generators + 2 PatchGAN Discriminators)
    and executes one complete adversarial + cycle-consistency + identity training step.
    """
    def __init__(
        self,
        monet_generator: nn.Module,
        photo_generator: nn.Module,
        monet_discriminator: nn.Module,
        photo_discriminator: nn.Module,
        lambda_cycle: float = 10.0,
        pool_size: int = 50,
    ):
        super().__init__()
        self.m_gen = monet_generator        # G_P2M: Photo -> Monet
        self.p_gen = photo_generator        # G_M2P: Monet -> Photo
        self.m_disc = monet_discriminator   # D_M: Real vs Fake Monet
        self.p_disc = photo_discriminator   # D_P: Real vs Fake Photo
        self.lambda_cycle = lambda_cycle

        # 50-image replay buffers stored in system RAM to save RTX 5060 VRAM
        self.fake_monet_pool = ImagePool(pool_size)
        self.fake_photo_pool = ImagePool(pool_size)

    def compile(
        self,
        m_gen_optimizer,
        p_gen_optimizer,
        m_disc_optimizer,
        p_disc_optimizer,
        gen_loss_fn,
        disc_loss_fn,
        cycle_loss_fn,
        identity_loss_fn,
    ):
        """Attaches optimizers and loss functions."""
        self.m_gen_optimizer = m_gen_optimizer
        self.p_gen_optimizer = p_gen_optimizer
        self.m_disc_optimizer = m_disc_optimizer
        self.p_disc_optimizer = p_disc_optimizer

        self.gen_loss_fn = gen_loss_fn
        self.disc_loss_fn = disc_loss_fn
        self.cycle_loss_fn = cycle_loss_fn
        self.identity_loss_fn = identity_loss_fn

    def train_step(self, batch_data):
        """Executes one mixed-precision (bfloat16) forward + backward pass for all 4 networks."""
        real_monet, real_photo = batch_data
        use_amp = real_monet.is_cuda

        self.m_gen.train()
        self.p_gen.train()
        self.m_disc.train()
        self.p_disc.train()

        # =========================================================
        # 1. FORWARD PASS FOR GENERATORS (WITH RTX 5060 TENSOR CORES)
        # =========================================================
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            fake_monet = self.m_gen(real_photo)
            cycled_photo = self.p_gen(fake_monet)

            fake_photo = self.p_gen(real_monet)
            cycled_monet = self.m_gen(fake_photo)

            same_monet = self.m_gen(real_monet)
            same_photo = self.p_gen(real_photo)

            disc_fake_monet = self.m_disc(fake_monet)
            disc_fake_photo = self.p_disc(fake_photo)

            monet_gen_loss = self.gen_loss_fn(disc_fake_monet)
            photo_gen_loss = self.gen_loss_fn(disc_fake_photo)

            total_cycle_loss = (
                self.cycle_loss_fn(real_monet, cycled_monet, self.lambda_cycle)
                + self.cycle_loss_fn(real_photo, cycled_photo, self.lambda_cycle)
            )

            total_monet_gen_loss = (
                monet_gen_loss
                + total_cycle_loss
                + self.identity_loss_fn(real_monet, same_monet, self.lambda_cycle)
            )
            total_photo_gen_loss = (
                photo_gen_loss
                + total_cycle_loss
                + self.identity_loss_fn(real_photo, same_photo, self.lambda_cycle)
            )

        # =========================================================
        # 2. BACKWARD PASS & OPTIMIZER STEP FOR GENERATORS
        # =========================================================
        self.m_gen_optimizer.zero_grad()
        self.p_gen_optimizer.zero_grad()

        combined_gen_loss = total_monet_gen_loss + total_photo_gen_loss - total_cycle_loss
        combined_gen_loss.backward()

        self.m_gen_optimizer.step()
        self.p_gen_optimizer.step()

        # =========================================================
        # 3. FORWARD & BACKWARD PASS FOR DISCRIMINATORS (WITH REPLAY BUFFER)
        # =========================================================
        self.m_disc_optimizer.zero_grad()
        fake_monet_from_pool = self.fake_monet_pool.query(fake_monet.detach())
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            disc_real_monet = self.m_disc(real_monet)
            disc_fake_monet_detached = self.m_disc(fake_monet_from_pool)
            monet_disc_loss = self.disc_loss_fn(disc_real_monet, disc_fake_monet_detached)
        monet_disc_loss.backward()
        self.m_disc_optimizer.step()

        self.p_disc_optimizer.zero_grad()
        fake_photo_from_pool = self.fake_photo_pool.query(fake_photo.detach())
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            disc_real_photo = self.p_disc(real_photo)
            disc_fake_photo_detached = self.p_disc(fake_photo_from_pool)
            photo_disc_loss = self.disc_loss_fn(disc_real_photo, disc_fake_photo_detached)
        photo_disc_loss.backward()
        self.p_disc_optimizer.step()

        return {
            "monet_gen_loss": total_monet_gen_loss.item(),
            "photo_gen_loss": total_photo_gen_loss.item(),
            "monet_disc_loss": monet_disc_loss.item(),
            "photo_disc_loss": photo_disc_loss.item(),
        }
