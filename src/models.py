"""Build the generators (U-Net and 9-Block ResNet) and 70x70 PatchGAN discriminator."""

import torch
import torch.nn as nn

OUTPUT_CHANNELS = 3


def downsample(in_channels: int, out_channels: int, size: int = 4, apply_instancenorm: bool = True):
    """
    Encoder downsampling block: Conv2d (stride=2) -> optional InstanceNorm2d -> LeakyReLU.
    Halves spatial resolution (H, W) -> (H/2, W/2).
    """
    padding = (size - 1) // 2

    layers = [
        nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=size,
            stride=2,
            padding=padding,
            bias=False,
        )
    ]
    nn.init.normal_(layers[-1].weight, mean=0.0, std=0.02)

    if apply_instancenorm:
        norm = nn.InstanceNorm2d(out_channels, affine=True)
        nn.init.normal_(norm.weight, mean=0.0, std=0.02)
        nn.init.constant_(norm.bias, 0.0)
        layers.append(norm)

    layers.append(nn.LeakyReLU(negative_slope=0.2, inplace=True))
    return nn.Sequential(*layers)


def upsample(in_channels: int, out_channels: int, size: int = 4, apply_dropout: bool = False):
    """
    Decoder upsampling block: ConvTranspose2d (stride=2) -> InstanceNorm2d -> optional Dropout -> ReLU.
    Doubles spatial resolution (H, W) -> (2H, 2W).
    """
    padding = (size - 1) // 2

    conv_t = nn.ConvTranspose2d(
        in_channels,
        out_channels,
        kernel_size=size,
        stride=2,
        padding=padding,
        bias=False,
    )
    nn.init.normal_(conv_t.weight, mean=0.0, std=0.02)

    norm = nn.InstanceNorm2d(out_channels, affine=True)
    nn.init.normal_(norm.weight, mean=0.0, std=0.02)
    nn.init.constant_(norm.bias, 0.0)

    layers = [conv_t, norm]

    if apply_dropout:
        layers.append(nn.Dropout(0.5))

    layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class UNetGenerator(nn.Module):
    """
    U-Net Generator with skip connections (Baseline 1).
    Input:  (batch_size, 3, 256, 256) in [-1, 1]
    Output: (batch_size, 3, 256, 256) in [-1, 1]
    """
    def __init__(self):
        super().__init__()

        self.down_stack = nn.ModuleList([
            downsample(3, 64, 4, apply_instancenorm=False),    # (bs, 64, 128, 128)
            downsample(64, 128, 4),                            # (bs, 128, 64, 64)
            downsample(128, 256, 4),                           # (bs, 256, 32, 32)
            downsample(256, 512, 4),                           # (bs, 512, 16, 16)
            downsample(512, 512, 4),                           # (bs, 512, 8, 8)
            downsample(512, 512, 4),                           # (bs, 512, 4, 4)
            downsample(512, 512, 4),                           # (bs, 512, 2, 2)
            downsample(512, 512, 4, apply_instancenorm=False), # (bs, 512, 1, 1)
        ])

        self.up_stack = nn.ModuleList([
            upsample(512, 512, 4, apply_dropout=True),   # -> (bs, 512, 2, 2) + skip(512) = 1024
            upsample(1024, 512, 4, apply_dropout=True),  # -> (bs, 512, 4, 4) + skip(512) = 1024
            upsample(1024, 512, 4, apply_dropout=True),  # -> (bs, 512, 8, 8) + skip(512) = 1024
            upsample(1024, 512, 4),                      # -> (bs, 512, 16, 16) + skip(512) = 1024
            upsample(1024, 256, 4),                      # -> (bs, 256, 32, 32) + skip(256) = 512
            upsample(512, 128, 4),                       # -> (bs, 128, 64, 64) + skip(128) = 256
            upsample(256, 64, 4),                        # -> (bs, 64, 128, 128) + skip(64) = 128
        ])

        self.last_conv = nn.ConvTranspose2d(128, OUTPUT_CHANNELS, kernel_size=4, stride=2, padding=1)
        nn.init.normal_(self.last_conv.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.last_conv.bias, 0.0)
        self.tanh = nn.Tanh()

    def forward(self, x):
        skips = []
        for down in self.down_stack:
            x = down(x)
            skips.append(x)

        skips = reversed(skips[:-1])
        for up, skip in zip(self.up_stack, skips):
            x = up(x)
            x = torch.cat([x, skip], dim=1)

        return self.tanh(self.last_conv(x))


class ResidualBlock(nn.Module):
    """
    Standard CycleGAN Residual Block with ReflectionPad2d and InstanceNorm2d.
    Prevents border artifacts and preserves spatial dimensions (256 channels, 64x64).
    """
    def __init__(self, features: int):
        super().__init__()
        block = [
            nn.ReflectionPad2d(1),
            nn.Conv2d(features, features, kernel_size=3, bias=False),
            nn.InstanceNorm2d(features, affine=True),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(features, features, kernel_size=3, bias=False),
            nn.InstanceNorm2d(features, affine=True),
        ]
        self.block = nn.Sequential(*block)

        # Initialize weights to match standard CycleGAN N(0.0, 0.02)
        for m in self.block:
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
            elif isinstance(m, nn.InstanceNorm2d):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        return x + self.block(x)


class ResNetGenerator(nn.Module):
    """
    9-Block ResNet Generator (Exact architecture used in Zhu et al. & Lugo-Torres et al.).
    Input:  (batch_size, 3, 256, 256) in [-1, 1]
    Output: (batch_size, 3, 256, 256) in [-1, 1]
    """
    def __init__(self, num_residual_blocks: int = 9):
        super().__init__()

        # 1. Initial 7x7 Convolution: (bs, 3, 256, 256) -> (bs, 64, 256, 256)
        model = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(3, 64, kernel_size=7, bias=False),
            nn.InstanceNorm2d(64, affine=True),
            nn.ReLU(inplace=True),
        ]

        # 2. Downsampling (2 blocks): 256x256 -> 128x128 -> 64x64
        in_features = 64
        out_features = in_features * 2
        for _ in range(2):
            model += [
                nn.Conv2d(in_features, out_features, kernel_size=3, stride=2, padding=1, bias=False),
                nn.InstanceNorm2d(out_features, affine=True),
                nn.ReLU(inplace=True),
            ]
            in_features = out_features
            out_features = in_features * 2

        # 3. Residual Bottleneck (9 Residual Blocks at 256 channels, 64x64)
        for _ in range(num_residual_blocks):
            model += [ResidualBlock(in_features)]

        # 4. Upsampling (2 blocks): 64x64 -> 128x128 -> 256x256
        out_features = in_features // 2
        for _ in range(2):
            model += [
                nn.ConvTranspose2d(
                    in_features, out_features, kernel_size=3, stride=2, padding=1, output_padding=1, bias=False
                ),
                nn.InstanceNorm2d(out_features, affine=True),
                nn.ReLU(inplace=True),
            ]
            in_features = out_features
            out_features = in_features // 2

        # 5. Output 7x7 Convolution -> Tanh in [-1, 1]
        model += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(64, OUTPUT_CHANNELS, kernel_size=7),
            nn.Tanh(),
        ]

        self.model = nn.Sequential(*model)

        # Initialize outer Conv2d and InstanceNorm2d weights from Normal(0.0, 0.02)
        for m in self.model:
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.InstanceNorm2d):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        return self.model(x)


class PatchGANDiscriminator(nn.Module):
    """
    70x70 PatchGAN Discriminator (Identical to Lugo-Torres et al. & CycleGAN).
    Input:  (batch_size, 3, 256, 256)
    Output: (batch_size, 1, 30, 30) patch-level real/fake logits
    """
    def __init__(self):
        super().__init__()

        self.down1 = downsample(3, 64, 4, apply_instancenorm=False)  # (bs, 64, 128, 128)
        self.down2 = downsample(64, 128, 4)                          # (bs, 128, 64, 64)
        self.down3 = downsample(128, 256, 4)                         # (bs, 256, 32, 32)

        self.zero_pad1 = nn.ZeroPad2d(1)
        self.conv = nn.Conv2d(256, 512, kernel_size=4, stride=1, padding=0, bias=False)
        nn.init.normal_(self.conv.weight, mean=0.0, std=0.02)

        self.norm1 = nn.InstanceNorm2d(512, affine=True)
        nn.init.normal_(self.norm1.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.norm1.bias, 0.0)

        self.leaky_relu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

        self.zero_pad2 = nn.ZeroPad2d(1)
        self.last = nn.Conv2d(512, 1, kernel_size=4, stride=1, padding=0)
        nn.init.normal_(self.last.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.last.bias, 0.0)

    def forward(self, x):
        x = self.down1(x)
        x = self.down2(x)
        x = self.down3(x)
        x = self.zero_pad1(x)
        x = self.conv(x)
        x = self.norm1(x)
        x = self.leaky_relu(x)
        x = self.zero_pad2(x)
        x = self.last(x)
        return x


if __name__ == "__main__":
    unet = UNetGenerator()
    resnet = ResNetGenerator(num_residual_blocks=9)
    disc = PatchGANDiscriminator()

    dummy_photo = torch.randn(1, 3, 256, 256)
    fake_unet = unet(dummy_photo)
    fake_resnet = resnet(dummy_photo)
    patch_preds = disc(fake_resnet)

    print("UNet Output shape         :", fake_unet.shape)     # torch.Size([1, 3, 256, 256])
    print("ResNet-9 Output shape     :", fake_resnet.shape)   # torch.Size([1, 3, 256, 256])
    print("Discriminator Output shape:", patch_preds.shape)   # torch.Size([1, 1, 30, 30])
