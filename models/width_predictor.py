import torch
import torch.nn as nn

from models.text_encoder import CharacterTextEncoder


class HandwritingWidthPredictor(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim=96,
        hidden_size=128,
        lstm_layers=2,
        dropout=0.2,
        style_dim=256
    ):

        super().__init__()

        self.text_encoder = CharacterTextEncoder(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            hidden_size=hidden_size,
            num_layers=lstm_layers,
            dropout=dropout
        )

        # Text: 256
        # Style: 256
        # Metadata: 3

        input_dim = 256 + style_dim + 3

        self.regressor = nn.Sequential(

            nn.Linear(input_dim, 256),

            nn.LayerNorm(256),

            nn.GELU(),

            nn.Dropout(0.15),

            nn.Linear(256, 128),

            nn.LayerNorm(128),

            nn.GELU(),

            nn.Dropout(0.10),

            nn.Linear(128, 1)
        )  
    def forward(
        self,
        tokens,
        lengths,
        style_embedding,
        content_widths,
        word_counts
    ):

        # ----------------------------------------
        # TEXT ENCODING
        # ----------------------------------------

        # Keep lengths in their original form here.
        # CharacterTextEncoder internally moves them
        # to CPU for pack_padded_sequence.

        _, text_embedding, _ = self.text_encoder(
            tokens,
            lengths
        )

        # ----------------------------------------
        # DEVICE ALIGNMENT
        # ----------------------------------------

        device = text_embedding.device

        style_embedding = style_embedding.to(device)

        content_widths = content_widths.to(
            device=device,
            dtype=torch.float32
        )

        word_counts = word_counts.to(
            device=device,
            dtype=torch.float32
        )

        # Make a GPU copy of sequence lengths.
        # Do not change the original lengths tensor.

        lengths_metadata = lengths.to(
            device=device,
            dtype=torch.float32
        )

        # ----------------------------------------
        # METADATA FEATURES
        # ----------------------------------------

        log_content_width = torch.log(
            content_widths.clamp(min=1) / 512.0
        ).unsqueeze(1)

        normalized_char_count = (
            lengths_metadata / 100.0
        ).unsqueeze(1)

        normalized_word_count = (
            word_counts / 20.0
        ).unsqueeze(1)

        metadata = torch.cat(
            [
                log_content_width,
                normalized_char_count,
                normalized_word_count
            ],
            dim=1
        )

        # ----------------------------------------
        # FEATURE FUSION
        # ----------------------------------------

        combined = torch.cat(
            [
                text_embedding,
                style_embedding,
                metadata
            ],
            dim=1
        )

        # ----------------------------------------
        # WIDTH PREDICTION
        # ----------------------------------------

        log_width_ratio = self.regressor(
            combined
        ).squeeze(1)

        return log_width_ratio


    @staticmethod
    def predict_width(
        log_width_ratio,
        content_widths
    ):

        scale = torch.exp(
            log_width_ratio.clamp(-2.0, 2.0)
        )

        predicted_widths = (
            content_widths.float() * scale
        )

        return predicted_widths.round().long()