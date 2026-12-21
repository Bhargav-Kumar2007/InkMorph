
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):

    def __init__(self, channels):

        super().__init__()

        self.conv1 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=1,
            bias=False
        )

        self.norm1 = nn.GroupNorm(
            8,
            channels
        )

        self.conv2 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=1,
            bias=False
        )

        self.norm2 = nn.GroupNorm(
            8,
            channels
        )

        self.activation = nn.SiLU(inplace=True)

    def forward(self, x):

        residual = x

        x = self.activation(
            self.norm1(
                self.conv1(x)
            )
        )

        x = self.norm2(
            self.conv2(x)
        )

        return self.activation(x + residual)


class DownsampleBlock(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels
    ):

        super().__init__()

        self.block = nn.Sequential(

            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False
            ),

            nn.GroupNorm(
                8,
                out_channels
            ),

            nn.SiLU(inplace=True),

            ResidualBlock(out_channels)
        )

    def forward(self, x):
        return self.block(x)


class WriterStyleEncoder(nn.Module):

    def __init__(
        self,
        num_writers,
        embedding_dim=256
    ):

        super().__init__()

        # Input: B x 1 x 64 x 512

        self.stem = nn.Sequential(

            nn.Conv2d(
                1,
                32,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False
            ),

            nn.GroupNorm(8, 32),

            nn.SiLU(inplace=True),

            ResidualBlock(32)
        )

        self.down1 = DownsampleBlock(
            32,
            64
        )

        self.down2 = DownsampleBlock(
            64,
            128
        )

        self.down3 = DownsampleBlock(
            128,
            256
        )

        self.projection = nn.Sequential(

            nn.Linear(
                256,
                embedding_dim
            ),

            nn.LayerNorm(
                embedding_dim
            )
        )

        # Classification head is used during training.

        self.classifier = nn.Linear(
            embedding_dim,
            num_writers
        )

    def encode(self, images, valid_widths):

        x = self.stem(images)

        x = self.down1(x)
        x = self.down2(x)
        x = self.down3(x)

        # Total horizontal stride = 16.

        feature_height = x.shape[2]
        feature_width = x.shape[3]

        valid_feature_widths = torch.div(
            valid_widths + 15,
            16,
            rounding_mode="floor"
        )

        positions = torch.arange(
            feature_width,
            device=x.device
        )

        mask = (
            positions.unsqueeze(0)
            <
            valid_feature_widths.unsqueeze(1)
        )

        mask = mask[:, None, None, :].to(x.dtype)

        # Mask the right padding before pooling.

        x = x * mask

        denominator = (
            valid_feature_widths.clamp(min=1)
            * feature_height
        ).to(x.dtype)

        pooled = x.sum(
            dim=(2, 3)
        ) / denominator.unsqueeze(1)

        embedding = self.projection(pooled)

        embedding = F.normalize(
            embedding,
            p=2,
            dim=1
        )

        return embedding

    def forward(self, images, valid_widths):

        embedding = self.encode(
            images,
            valid_widths
        )

        logits = self.classifier(
            embedding
        )

        return embedding, logits
