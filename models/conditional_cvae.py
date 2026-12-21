
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.text_encoder import CharacterTextEncoder


# ==================================================
# BASIC CONVOLUTION BLOCK
# ==================================================

class ConvNormAct(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        stride=1
    ):

        super().__init__()

        self.block = nn.Sequential(

            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                bias=False
            ),

            nn.GroupNorm(
                8,
                out_channels
            ),

            nn.SiLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


# ==================================================
# RESIDUAL BLOCK
# ==================================================

class ResidualConvBlock(nn.Module):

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


# ==================================================
# CONTENT FEATURE ENCODER
# ==================================================

class ContentFeatureEncoder(nn.Module):

    """
    Converts Times New Roman content maps into
    spatial features.

    Total spatial reduction:
        Height: 4x
        Width:  4x
    """

    def __init__(self):

        super().__init__()

        self.network = nn.Sequential(

            ConvNormAct(
                1,
                64,
                stride=2
            ),

            ResidualConvBlock(64),

            ConvNormAct(
                64,
                128,
                stride=2
            ),

            ResidualConvBlock(128),

            ConvNormAct(
                128,
                256
            ),

            ResidualConvBlock(256)

        )

    def forward(self, images):

        return self.network(images)


# ==================================================
# POSTERIOR IMAGE ENCODER
# ==================================================

class PosteriorImageEncoder(nn.Module):

    """
    Encodes the actual target handwriting during
    CVAE training.

    This network is not required during inference.
    """

    def __init__(self):

        super().__init__()

        self.network = nn.Sequential(

            ConvNormAct(
                1,
                64,
                stride=2
            ),

            ResidualConvBlock(64),

            ConvNormAct(
                64,
                128,
                stride=2
            ),

            ResidualConvBlock(128),

            ConvNormAct(
                128,
                256
            ),

            ResidualConvBlock(256)

        )

    def forward(self, images):

        return self.network(images)


# ==================================================
# CONDITIONED RESIDUAL BLOCK
# ==================================================

class FiLMResidualBlock(nn.Module):

    """
    Feature-wise Linear Modulation.

    The writer style and latent variation determine
    how this block processes its feature maps.
    """

    def __init__(
        self,
        channels,
        condition_dim
    ):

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

        self.film = nn.Linear(
            condition_dim,
            channels * 2
        )

        self.activation = nn.SiLU(inplace=True)

    def forward(self, x, condition):

        residual = x

        x = self.conv1(x)

        x = self.norm1(x)

        gamma, beta = self.film(
            condition
        ).chunk(2, dim=1)

        gamma = gamma.unsqueeze(-1).unsqueeze(-1)

        beta = beta.unsqueeze(-1).unsqueeze(-1)

        x = x * (1.0 + gamma) + beta

        x = self.activation(x)

        x = self.norm2(
            self.conv2(x)
        )

        return self.activation(
            x + residual
        )


# ==================================================
# CONDITIONAL PRIOR
# ==================================================

class ConditionalPrior(nn.Module):

    """
    p(z | text, style)
    """

    def __init__(
        self,
        text_dim=256,
        style_dim=256,
        latent_dim=64
    ):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(
                text_dim + style_dim,
                256
            ),

            nn.LayerNorm(256),

            nn.GELU(),

            nn.Linear(
                256,
                256
            ),

            nn.GELU()

        )

        self.projection = nn.Linear(
            256,
            latent_dim * 2
        )

    def forward(
        self,
        text_pooled,
        style_embedding
    ):

        condition = torch.cat(
            [
                text_pooled,
                style_embedding
            ],
            dim=1
        )

        features = self.network(condition)

        mu, logvar = self.projection(
            features
        ).chunk(2, dim=1)

        logvar = logvar.clamp(-8.0, 8.0)

        return mu, logvar


# ==================================================
# CONDITIONAL POSTERIOR
# ==================================================

class ConditionalPosterior(nn.Module):

    """
    q(z | target image, text, style)
    """

    def __init__(
        self,
        latent_dim=64,
        text_dim=256,
        style_dim=256
    ):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(
                256 + text_dim + style_dim,
                384
            ),

            nn.LayerNorm(384),

            nn.GELU(),

            nn.Linear(
                384,
                256
            ),

            nn.GELU()

        )

        self.projection = nn.Linear(
            256,
            latent_dim * 2
        )

    def forward(
        self,
        target_features,
        text_pooled,
        style_embedding
    ):

        combined = torch.cat(
            [
                target_features,
                text_pooled,
                style_embedding
            ],
            dim=1
        )

        hidden = self.network(combined)

        mu, logvar = self.projection(
            hidden
        ).chunk(2, dim=1)

        logvar = logvar.clamp(-8.0, 8.0)

        return mu, logvar


# ==================================================
# CONDITIONED IMAGE DECODER
# ==================================================

class HandwritingDecoder(nn.Module):

    def __init__(
        self,
        style_dim=256,
        latent_dim=64
    ):

        super().__init__()

        condition_dim = style_dim + latent_dim

        self.block0 = FiLMResidualBlock(
            256,
            condition_dim
        )

        self.up1 = nn.Conv2d(
            256,
            128,
            kernel_size=3,
            padding=1
        )

        self.block1 = FiLMResidualBlock(
            128,
            condition_dim
        )

        self.up2 = nn.Conv2d(
            128,
            64,
            kernel_size=3,
            padding=1
        )

        self.block2 = FiLMResidualBlock(
            64,
            condition_dim
        )

        self.output = nn.Sequential(

            nn.Conv2d(
                64,
                32,
                kernel_size=3,
                padding=1
            ),

            nn.SiLU(inplace=True),

            nn.Conv2d(
                32,
                1,
                kernel_size=3,
                padding=1
            ),

            nn.Sigmoid()

        )

    def forward(
        self,
        content_features,
        style_embedding,
        latent
    ):

        condition = torch.cat(
            [
                style_embedding,
                latent
            ],
            dim=1
        )

        x = self.block0(
            content_features,
            condition
        )

        # H: 16 -> 32
        # W: W/4 -> W/2

        x = F.interpolate(
            x,
            scale_factor=2,
            mode="bilinear",
            align_corners=False
        )

        x = F.silu(
            self.up1(x)
        )

        x = self.block1(
            x,
            condition
        )

        # H: 32 -> 64
        # W: W/2 -> W

        x = F.interpolate(
            x,
            scale_factor=2,
            mode="bilinear",
            align_corners=False
        )

        x = F.silu(
            self.up2(x)
        )

        x = self.block2(
            x,
            condition
        )

        return self.output(x)


# ==================================================
# COMPLETE CONDITIONAL CVAE
# ==================================================

class ConditionalHandwritingCVAE(nn.Module):

    def __init__(
        self,
        vocab_size,
        style_dim=256,
        latent_dim=64,
        embedding_dim=96,
        text_hidden_size=128,
        text_layers=2
    ):

        super().__init__()

        self.style_dim = style_dim

        self.latent_dim = latent_dim

        self.text_encoder = CharacterTextEncoder(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            hidden_size=text_hidden_size,
            num_layers=text_layers,
            dropout=0.2
        )

        self.content_encoder = ContentFeatureEncoder()

        self.posterior_encoder = PosteriorImageEncoder()

        # Character-level cross attention.

        self.cross_attention = nn.MultiheadAttention(
            embed_dim=256,
            num_heads=4,
            dropout=0.1,
            batch_first=True
        )

        self.cross_norm = nn.LayerNorm(256)

        self.prior = ConditionalPrior(
            text_dim=256,
            style_dim=style_dim,
            latent_dim=latent_dim
        )

        self.posterior = ConditionalPosterior(
            latent_dim=latent_dim,
            text_dim=256,
            style_dim=style_dim
        )

        self.decoder = HandwritingDecoder(
            style_dim=style_dim,
            latent_dim=latent_dim
        )

    # ------------------------------------------------
    # REPARAMETERIZATION
    # ------------------------------------------------

    @staticmethod
    def reparameterize(mu, logvar):

        std = torch.exp(
            0.5 * logvar
        )

        epsilon = torch.randn_like(std)

        return mu + epsilon * std

    # ------------------------------------------------
    # WIDTH CALCULATION
    # ------------------------------------------------

    @staticmethod
    def padded_output_width(target_widths):

        maximum = int(
            target_widths.max().item()
        )

        return (
            math.ceil(maximum / 16) * 16
        )

    # ------------------------------------------------
    # CONTENT FEATURE ALIGNMENT
    # ------------------------------------------------

    def align_content_features(
        self,
        content_images,
        content_widths,
        target_widths,
        output_width
    ):

        encoded = self.content_encoder(
            content_images
        )

        batch_size = encoded.shape[0]

        channels = encoded.shape[1]

        height = encoded.shape[2]

        output_feature_width = output_width // 4

        aligned = encoded.new_zeros(
            batch_size,
            channels,
            height,
            output_feature_width
        )

        for i in range(batch_size):

            source_width = math.ceil(
                int(content_widths[i].item()) / 4
            )

            target_feature_width = math.ceil(
                int(target_widths[i].item()) / 4
            )

            source = encoded[
                i:i + 1,
                :,
                :,
                :source_width
            ]

            resized = F.interpolate(
                source,
                size=(
                    height,
                    target_feature_width
                ),
                mode="bilinear",
                align_corners=False
            )

            aligned[
                i:i + 1,
                :,
                :,
                :target_feature_width
            ] = resized

        return aligned

    # ------------------------------------------------
    # CONTENT-CHARACTER CROSS ATTENTION
    # ------------------------------------------------

    def apply_cross_attention(
        self,
        content_features,
        text_features,
        text_mask
    ):

        # Convert spatial features into an
        # ordered horizontal sequence.

        spatial = content_features.mean(
            dim=2
        )

        spatial = spatial.transpose(
            1,
            2
        )

        # B x W/4 x 256

        attended, _ = self.cross_attention(
            query=spatial,
            key=text_features,
            value=text_features,
            key_padding_mask=~text_mask.bool(),
            need_weights=False
        )

        spatial = self.cross_norm(
            spatial + attended
        )

        context = spatial.transpose(
            1,
            2
        ).unsqueeze(2)

        # Broadcast the character context
        # over the vertical feature dimension.

        context = context.expand(
            -1,
            -1,
            content_features.shape[2],
            -1
        )

        return content_features + context

    # ------------------------------------------------
    # POSTERIOR IMAGE POOLING
    # ------------------------------------------------

    def encode_target_image(
        self,
        target_images,
        target_widths
    ):

        features = self.posterior_encoder(
            target_images
        )

        feature_width = features.shape[-1]

        valid_widths = torch.div(
            target_widths + 3,
            4,
            rounding_mode="floor"
        )

        positions = torch.arange(
            feature_width,
            device=features.device
        )

        mask = (
            positions.unsqueeze(0)
            <
            valid_widths.unsqueeze(1)
        )

        mask = mask[
            :,
            None,
            None,
            :
        ].to(features.dtype)

        masked = features * mask

        denominator = (
            valid_widths.clamp(min=1)
            * features.shape[2]
        ).to(features.dtype)

        pooled = masked.sum(
            dim=(2, 3)
        ) / denominator.unsqueeze(1)

        return pooled

    # ------------------------------------------------
    # CONDITIONAL KL DIVERGENCE
    # ------------------------------------------------

    @staticmethod
    def kl_divergence(
        q_mu,
        q_logvar,
        p_mu,
        p_logvar
    ):

        q_var = torch.exp(q_logvar)

        p_var = torch.exp(p_logvar)

        kl = 0.5 * (

            p_logvar
            - q_logvar

            + (
                q_var
                + (q_mu - p_mu).pow(2)
            ) / p_var

            - 1.0

        )

        # Average across latent dimensions and batch.

        return kl.sum(dim=1).mean()

    # ------------------------------------------------
    # FORWARD
    # ------------------------------------------------

    def forward(
        self,
        content_images,
        content_widths,
        tokens,
        text_lengths,
        style_embedding,
        target_widths,
        target_images=None,
        sample_posterior=True
    ):

        device = content_images.device

        content_widths = content_widths.to(device)

        target_widths = target_widths.to(device)

        style_embedding = style_embedding.to(device)

        # ------------------------------------------------
        # TEXT FEATURES
        # ------------------------------------------------

        text_features, text_pooled, text_mask = (
            self.text_encoder(
                tokens,
                text_lengths
            )
        )

        # ------------------------------------------------
        # CONDITIONAL PRIOR
        # ------------------------------------------------

        p_mu, p_logvar = self.prior(
            text_pooled,
            style_embedding
        )

        # ------------------------------------------------
        # DETERMINE OUTPUT CANVAS
        # ------------------------------------------------

        if target_images is not None:

            output_width = target_images.shape[-1]

            if output_width % 16 != 0:

                raise ValueError(
                    "Target image width must be divisible by 16."
                )

        else:

            output_width = self.padded_output_width(
                target_widths
            )

        # ------------------------------------------------
        # CONTENT IMAGE FEATURES
        # ------------------------------------------------

        content_features = self.align_content_features(
            content_images,
            content_widths,
            target_widths,
            output_width
        )

        content_features = self.apply_cross_attention(
            content_features,
            text_features,
            text_mask
        )

        # ------------------------------------------------
        # POSTERIOR OR PRIOR SAMPLING
        # ------------------------------------------------

        q_mu = None

        q_logvar = None

        if target_images is not None:

            target_features = self.encode_target_image(
                target_images,
                target_widths
            )

            q_mu, q_logvar = self.posterior(
                target_features,
                text_pooled,
                style_embedding
            )

            if sample_posterior:

                latent = self.reparameterize(
                    q_mu,
                    q_logvar
                )

            else:

                latent = q_mu

        else:

            latent = self.reparameterize(
                p_mu,
                p_logvar
            )

        # ------------------------------------------------
        # DECODE HANDWRITING
        # ------------------------------------------------

        reconstruction = self.decoder(
            content_features,
            style_embedding,
            latent
        )

        return {

            "reconstruction": reconstruction,

            "prior_mu": p_mu,

            "prior_logvar": p_logvar,

            "posterior_mu": q_mu,

            "posterior_logvar": q_logvar,

            "latent": latent,

            "text_features": text_features,

            "text_pooled": text_pooled,

            "output_width": output_width

        }

    # ------------------------------------------------
    # INFERENCE
    # ------------------------------------------------

    @torch.inference_mode()
    def generate(
        self,
        content_images,
        content_widths,
        tokens,
        text_lengths,
        style_embedding,
        target_widths,
        sample=True
    ):

        result = self.forward(
            content_images=content_images,
            content_widths=content_widths,
            tokens=tokens,
            text_lengths=text_lengths,
            style_embedding=style_embedding,
            target_widths=target_widths,
            target_images=None
        )

        # For deterministic evaluation, use the
        # conditional prior mean.

        if not sample:

            latent = result["prior_mu"]

            text_features = result["text_features"]

            text_mask = torch.arange(
                text_features.shape[1],
                device=text_features.device
            ).unsqueeze(0) < text_lengths.to(
                text_features.device
            ).unsqueeze(1)

            content_features = self.align_content_features(
                content_images,
                content_widths,
                target_widths,
                result["output_width"]
            )

            content_features = self.apply_cross_attention(
                content_features,
                text_features,
                text_mask
            )

            reconstruction = self.decoder(
                content_features,
                style_embedding,
                latent
            )

            result["reconstruction"] = reconstruction
            result["latent"] = latent

        return result
