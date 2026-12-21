
import torch
import torch.nn as nn

from torch.nn.utils.rnn import (
    pack_padded_sequence,
    pad_packed_sequence
)


class CharacterTextEncoder(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim=96,
        hidden_size=128,
        num_layers=2,
        dropout=0.2,
        padding_idx=0
    ):

        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=padding_idx
        )

        self.embedding_dropout = nn.Dropout(dropout)

        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        self.output_norm = nn.LayerNorm(
            hidden_size * 2
        )

        self.output_dim = hidden_size * 2

    def forward(self, tokens, lengths):

        """
        Args:
            tokens: B x L, padded character IDs.
            lengths: B, actual sequence lengths.

        Returns:
            features: B x L x 256
            pooled: B x 256
            mask: B x L
        """

        if tokens.ndim != 2:
            raise ValueError(
                "Expected tokens with shape B x L"
            )

        if torch.any(lengths <= 0):
            raise ValueError(
                "All text sequences must have positive lengths"
            )

        if torch.any(lengths > tokens.shape[1]):
            raise ValueError(
                "Text length exceeds padded sequence length"
            )

        lengths_cpu = lengths.detach().cpu()

        # Character embeddings.

        embedded = self.embedding(tokens)

        embedded = self.embedding_dropout(
            embedded
        )

        # Pack sequences to prevent the LSTM from
        # treating padding as actual text.

        packed = pack_padded_sequence(
            embedded,
            lengths_cpu,
            batch_first=True,
            enforce_sorted=False
        )

        encoded, _ = self.lstm(packed)

        # Restore padded sequence format.

        features, _ = pad_packed_sequence(
            encoded,
            batch_first=True,
            total_length=tokens.shape[1]
        )

        features = self.output_norm(features)

        # Create character-validity mask.

        positions = torch.arange(
            tokens.shape[1],
            device=tokens.device
        )

        mask = (
            positions.unsqueeze(0)
            <
            lengths.to(tokens.device).unsqueeze(1)
        )

        # Masked mean pooling for a sentence-level vector.

        masked_features = (
            features * mask.unsqueeze(-1)
        )

        pooled = (
            masked_features.sum(dim=1)
            /
            lengths.to(
                device=tokens.device,
                dtype=features.dtype
            ).unsqueeze(1)
        )

        return features, pooled, mask
