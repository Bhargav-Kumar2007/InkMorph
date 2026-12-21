
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.block = nn.Sequential(

            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),

            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class CRNN(nn.Module):

    def __init__(
        self,
        num_classes,
        hidden_size=256,
        lstm_layers=2,
        dropout=0.2
    ):

        super().__init__()

        self.num_classes = num_classes

        # ------------------------------------------------
        # CNN FEATURE EXTRACTOR
        # ------------------------------------------------

        self.cnn = nn.Sequential(

            # Input: B x 1 x 64 x W

            ConvBlock(1, 64),

            # H / 2, W / 2
            nn.MaxPool2d(
                kernel_size=2,
                stride=2
            ),

            ConvBlock(64, 128),

            # H / 4, W / 4
            nn.MaxPool2d(
                kernel_size=2,
                stride=2
            ),

            ConvBlock(128, 256),

            ConvBlock(256, 256),

            # H / 8, W / 4
            nn.MaxPool2d(
                kernel_size=(2, 1),
                stride=(2, 1)
            ),

            ConvBlock(256, 384),

            ConvBlock(384, 384),

            # H / 16, W / 4
            nn.MaxPool2d(
                kernel_size=(2, 1),
                stride=(2, 1)
            ),

            ConvBlock(384, 512)
        )

        # ------------------------------------------------
        # BIDIRECTIONAL LSTM
        # ------------------------------------------------

        self.sequence_model = nn.LSTM(

            input_size=512,

            hidden_size=hidden_size,

            num_layers=lstm_layers,

            batch_first=True,

            bidirectional=True,

            dropout=dropout if lstm_layers > 1 else 0.0
        )

        # ------------------------------------------------
        # CHARACTER CLASSIFIER
        # ------------------------------------------------

        self.dropout = nn.Dropout(dropout)

        self.classifier = nn.Linear(
            hidden_size * 2,
            num_classes
        )

        self._initialize_weights()

    def _initialize_weights(self):

        for module in self.modules():

            if isinstance(module, nn.Conv2d):

                nn.init.kaiming_normal_(
                    module.weight,
                    nonlinearity="relu"
                )

            elif isinstance(module, nn.Linear):

                nn.init.xavier_uniform_(
                    module.weight
                )

                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    @staticmethod
    def output_lengths(widths):

        # Exactly two horizontal 2x pooling operations.

        return torch.div(
            widths,
            4,
            rounding_mode="floor"
        )

    def forward(self, images):

        # images: B x 1 x 64 x W

        if images.ndim != 4:
            raise ValueError(
                "Expected images with shape B x 1 x H x W"
            )

        features = self.cnn(images)

        # B x 512 x 4 x W/4

        # Collapse the vertical feature dimension.

        features = features.mean(dim=2)

        # B x 512 x W/4

        # Convert into sequence format.

        features = features.transpose(1, 2)

        # B x W/4 x 512

        sequence, _ = self.sequence_model(features)

        sequence = self.dropout(sequence)

        logits = self.classifier(sequence)

        # CTC expects T x B x C.

        logits = logits.float()

        log_probs = F.log_softmax(
            logits,
            dim=-1
        )

        log_probs = log_probs.transpose(0, 1)

        return log_probs
