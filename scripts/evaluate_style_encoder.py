
from pathlib import Path
import sys
import csv

import numpy as np
import torch

from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.style_encoder import WriterStyleEncoder
from training.style_data import IAMStyleDataset


CHECKPOINT = ROOT / "checkpoints/style_encoder/best.pt"

VALIDATION_CSV = (
    ROOT / "data/processed/validation2_preprocessed.csv"
)

OUTPUT_DIR = ROOT / "evaluation"


@torch.inference_mode()
def main():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    device = torch.device("cuda")

    checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=True
    )

    config = checkpoint["config"]

    writer_to_label = checkpoint["writer_to_label"]

    model = WriterStyleEncoder(
        num_writers=len(writer_to_label),
        embedding_dim=config["embedding_dim"]
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    dataset = IAMStyleDataset(
        VALIDATION_CSV,
        training=False
    )

    loader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    embeddings_list = []
    writer_ids = []

    for batch in loader:

        images = batch["image"].to(
            device,
            non_blocking=True
        )

        widths = batch["valid_width"].to(
            device,
            non_blocking=True
        )

        embeddings = model.encode(
            images,
            widths
        )

        embeddings_list.append(
            embeddings.cpu().numpy()
        )

        writer_ids.extend(
            batch["writer_id"]
        )

    embeddings = np.concatenate(
        embeddings_list,
        axis=0
    )

    writer_ids = np.asarray(writer_ids)

    # Pairwise cosine similarities.
    similarities = embeddings @ embeddings.T

    n = len(writer_ids)

    i, j = np.triu_indices(n, k=1)

    scores = similarities[i, j]

    labels = (
        writer_ids[i] == writer_ids[j]
    ).astype(np.uint8)

    auc = roc_auc_score(
        labels,
        scores
    )

    # Nearest-neighbour retrieval.
    similarities = similarities.copy()

    np.fill_diagonal(
        similarities,
        -np.inf
    )

    nearest = similarities.argmax(axis=1)

    top1 = np.mean(
        writer_ids[nearest] == writer_ids
    )

    print("=" * 55)
    print("STYLE ENCODER - VALIDATION 2")
    print("=" * 55)

    print("Samples:", n)
    print("Unique writers:", len(np.unique(writer_ids)))

    print("Embedding shape:", embeddings.shape)

    print(f"ROC-AUC: {auc:.6f}")

    print(f"Top-1 retrieval: {top1:.6f}")

    print("=" * 55)

    # Save embeddings for future analysis.
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    np.savez_compressed(
        OUTPUT_DIR / "style_validation2_embeddings.npz",
        embeddings=embeddings,
        writer_ids=writer_ids
    )

    print("Embeddings saved.")


if __name__ == "__main__":
    main()
