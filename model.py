import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================================================
# Weight Initialization
# =========================================================

def weights_init(m):
    classname = m.__class__.__name__

    if classname.find("Conv") != -1:
        weight = m.weight_orig if hasattr(m, "weight_orig") else m.weight
        nn.init.normal_(weight.data, 0.0, 0.02)

    elif classname.find("BatchNorm") != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


# =========================================================
# Spectral Norm Helper
# =========================================================

def sn(module, use_sn=True):
    if use_sn:
        return nn.utils.spectral_norm(module)
    return module


GEN_CHANNELS = {
    64: [512, 512, 256, 128, 64],
    128: [512, 512, 256, 128, 64, 32],
    256: [512, 512, 512, 256, 128, 64, 32],
}

LEGACY_GEN_CHANNELS = {
    64: [512, 256, 128, 64, 32],
    128: [512, 256, 128, 64, 32, 16],
    256: [512, 512, 256, 128, 64, 32, 16],
}

DISC_CHANNELS = {
    64: [64, 128, 256, 512, 512],
    128: [64, 128, 256, 512, 512, 512],
    256: [64, 128, 256, 512, 512, 512, 512],
}


def get_channels(image_size, channel_map):
    if image_size not in channel_map:
        sizes = ", ".join(str(size) for size in channel_map)
        raise ValueError(f"image_size must be one of: {sizes}")
    return channel_map[image_size]


def get_gen_channels(image_size, channel_profile):
    if channel_profile == "improved":
        return get_channels(image_size, GEN_CHANNELS)

    if channel_profile == "legacy":
        return get_channels(image_size, LEGACY_GEN_CHANNELS)

    raise ValueError("channel_profile must be 'improved' or 'legacy'")


class SelfAttention(nn.Module):
    def __init__(self, channels, use_sn=False):
        super().__init__()

        attention_channels = max(1, channels // 8)
        self.query = sn(nn.Conv2d(channels, attention_channels, 1), use_sn)
        self.key = sn(nn.Conv2d(channels, attention_channels, 1), use_sn)
        self.value = sn(nn.Conv2d(channels, channels, 1), use_sn)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        batch, channels, height, width = x.shape
        tokens = height * width

        query = self.query(x).view(batch, -1, tokens).permute(0, 2, 1)
        key = self.key(x).view(batch, -1, tokens)
        value = self.value(x).view(batch, channels, tokens)

        attention = torch.bmm(query, key)
        attention = F.softmax(attention, dim=-1)

        out = torch.bmm(value, attention.permute(0, 2, 1))
        out = out.view(batch, channels, height, width)

        return x + self.gamma * out


# =========================================================
# Residual Generator Block
# Upsample + Conv instead of ConvTranspose
# Cleaner images, fewer checkerboard artifacts
# =========================================================

class GenBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.main = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),

            nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(True),

            nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels)
        )

        self.skip = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),

            nn.Conv2d(in_channels, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        out = self.main(x)
        skip = self.skip(x)

        return F.relu(out + skip, inplace=True)


# =========================================================
# Generator
# Output: configurable RGB image size
# =========================================================

class Generator(nn.Module):
    def __init__(
        self,
        latent_dim=128,
        image_size=128,
        use_attention=True,
        channel_profile="improved",
    ):
        super().__init__()

        self.latent_dim = latent_dim
        self.image_size = image_size
        self.channel_profile = channel_profile
        channels = get_gen_channels(image_size, channel_profile)
        if channel_profile == "legacy":
            use_attention = False

        # 1x1 -> 4x4
        self.initial = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, channels[0], 4, 1, 0, bias=False),
            nn.BatchNorm2d(channels[0]),
            nn.ReLU(True)
        )

        self.blocks = nn.ModuleList(
            GenBlock(channels[i], channels[i + 1])
            for i in range(len(channels) - 1)
        )

        self.attention_after_block = None
        self.attention = None
        current_resolution = 4
        for i in range(len(self.blocks)):
            current_resolution *= 2
            if use_attention and current_resolution == 32:
                self.attention_after_block = i
                self.attention = SelfAttention(channels[i + 1], use_sn=False)
                break

        self.to_rgb = nn.Sequential(
            nn.Conv2d(channels[-1], 3, 3, 1, 1),
            nn.Tanh()
        )

    def forward(self, z):

        z = z.view(z.size(0), self.latent_dim, 1, 1)

        x = self.initial(z)

        for i, block in enumerate(self.blocks):
            x = block(x)
            if i == self.attention_after_block:
                x = self.attention(x)

        img = self.to_rgb(x)

        return img


# =========================================================
# Residual Discriminator Block
# No BatchNorm in discriminator
# SpectralNorm handles stability
# =========================================================

class DiscBlock(nn.Module):
    def __init__(self, in_channels, out_channels, use_sn=True):
        super().__init__()

        self.main = nn.Sequential(
            sn(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    3,
                    1,
                    1,
                    bias=False
                ),
                use_sn
            ),

            nn.LeakyReLU(0.2, inplace=True),

            sn(
                nn.Conv2d(
                    out_channels,
                    out_channels,
                    4,
                    2,
                    1,
                    bias=False
                ),
                use_sn
            )
        )

        self.skip = nn.Sequential(
            sn(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    1,
                    1,
                    0,
                    bias=False
                ),
                use_sn
            ),

            nn.AvgPool2d(2)
        )

    def forward(self, x):

        out = self.main(x)
        skip = self.skip(x)

        return F.leaky_relu(out + skip, 0.2, inplace=True)


# =========================================================
# Minibatch StdDev Layer
# Helps reduce mode collapse
# =========================================================

class MinibatchStdDev(nn.Module):
    def forward(self, x):

        std = torch.std(x, dim=0, keepdim=True, unbiased=False)

        mean_std = std.mean().view(1, 1, 1, 1)

        batch, _, height, width = x.shape

        std_feature = mean_std.expand(batch, 1, height, width)

        return torch.cat([x, std_feature], dim=1)


# =========================================================
# Discriminator
# =========================================================

class Discriminator(nn.Module):
    def __init__(self, image_size=128, use_sn=True, use_attention=True):
        super().__init__()

        self.image_size = image_size
        channels = get_channels(image_size, DISC_CHANNELS)

        self.from_rgb = sn(
            nn.Conv2d(3, channels[0], 3, 1, 1),
            use_sn
        )

        self.blocks = nn.ModuleList(
            DiscBlock(channels[i], channels[i + 1], use_sn)
            for i in range(len(channels) - 1)
        )

        self.attention_after_block = None
        self.attention = None
        current_resolution = image_size
        for i in range(len(self.blocks)):
            current_resolution //= 2
            if use_attention and current_resolution == 32:
                self.attention_after_block = i
                self.attention = SelfAttention(channels[i + 1], use_sn)
                break

        self.minibatch_std = MinibatchStdDev()

        self.final = nn.Sequential(

            sn(
                nn.Conv2d(channels[-1] + 1, channels[-1], 3, 1, 1),
                use_sn
            ),

            nn.LeakyReLU(0.2, inplace=True),

            sn(
                nn.Conv2d(channels[-1], 1, 4, 1, 0),
                use_sn
            )
        )

    def forward(self, x):

        x = self.from_rgb(x)

        x = F.leaky_relu(x, 0.2, inplace=True)

        for i, block in enumerate(self.blocks):
            x = block(x)
            if i == self.attention_after_block:
                x = self.attention(x)

        x = self.minibatch_std(x)

        x = self.final(x)

        return x.view(-1)


# =========================================================
# Test
# =========================================================

if __name__ == "__main__":

    latent_dim = 128
    image_size = 128

    G = Generator(latent_dim, image_size)
    D = Discriminator(image_size)

    G.apply(weights_init)
    D.apply(weights_init)

    z = torch.randn(8, latent_dim)

    fake_images = G(z)

    print("Fake image shape:", fake_images.shape)

    d_out = D(fake_images)

    print("Discriminator output shape:", d_out.shape)
