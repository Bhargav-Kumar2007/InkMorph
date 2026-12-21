
from pathlib import Path
import sys

import torch
import torch.nn as nn


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from models.crnn import CRNN

from training.data_loader import (
    CharacterVocabulary,
    create_dataloader
)


def main():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    device = torch.device("cuda")

    vocabulary = CharacterVocabulary.load()

    csv_path = (
        ROOT
        / "data"
        / "processed"
        / "train_preprocessed.csv"
    )

    dataset, loader = create_dataloader(
        csv_path,
        vocabulary,
        batch_size=4,
        shuffle=True
    )

    model = CRNN(
        num_classes=len(vocabulary),
        hidden_size=256,
        lstm_layers=2
    ).to(device)

    print("CRNN initialized")

    print(
        "Parameters:",
        f"{sum(p.numel() for p in model.parameters()):,}"
    )

    print("Device:", device)

    # Obtain one batch.

    batch = next(iter(loader))

    images = batch["images"].to(
        device,
        non_blocking=True
    )

    targets = batch["targets"]

    target_lengths = batch["target_lengths"]

    input_lengths = batch["input_lengths"]

    # ------------------------------------------------
    # FORWARD PASS
    # ------------------------------------------------

    model.train()

    log_probs = model(images)

    print("\nFORWARD PASS")

    print("Input shape:", tuple(images.shape))

    print("Output shape:", tuple(log_probs.shape))

    print("Input lengths:", input_lengths.tolist())

    print("Target lengths:", target_lengths.tolist())

    expected_timesteps = images.shape[-1] // 4

    assert log_probs.shape[0] == expected_timesteps

    assert log_probs.shape[1] == images.shape[0]

    assert log_probs.shape[2] == len(vocabulary)

    # ------------------------------------------------
    # CTC LOSS
    # ------------------------------------------------

    criterion = nn.CTCLoss(
        blank=vocabulary.blank_index,
        reduction="mean",
        zero_infinity=False
    )

    loss = criterion(
        log_probs,
        targets,
        input_lengths,
        target_lengths
    )

    if not torch.isfinite(loss):
        raise RuntimeError("CTC loss is not finite")

    print("\nCTC LOSS")

    print("Loss:", loss.item())

    # ------------------------------------------------
    # BACKPROPAGATION
    # ------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4
    )

    optimizer.zero_grad(set_to_none=True)

    loss.backward()

    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0
    )

    if not torch.isfinite(grad_norm):
        raise RuntimeError("Invalid gradients")

    optimizer.step()

    torch.cuda.synchronize()

    memory = (
        torch.cuda.max_memory_allocated()
        / 1024**3
    )

    print("\nBACKPROPAGATION")

    print("Gradient norm:", grad_norm.item())

    print("Optimizer step: PASSED")

    print("Peak GPU memory:", round(memory, 2), "GB")

    print("\nCRNN GPU TEST PASSED")


if __name__ == "__main__":

    torch.cuda.reset_peak_memory_stats()

    main()
