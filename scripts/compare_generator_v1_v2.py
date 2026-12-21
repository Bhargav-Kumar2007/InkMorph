
from pathlib import Path
import sys
import csv
import json

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.style_encoder import WriterStyleEncoder
from models.conditional_cvae import ConditionalHandwritingCVAE
from models.crnn import CRNN

from training.data_loader import CharacterVocabulary
from training.episodes import create_episode_loader

from training.metrics import greedy_decode, calculate_cer, edit_distance

from training.generator_losses import extract_reference_style, extract_generated_style

from generation.content_renderer import render_content_batch


DEVICE = torch.device("cuda")

STYLE_PATH = ROOT / "checkpoints/style_encoder/best.pt"
CRNN_PATH = ROOT / "checkpoints/crnn/best.pt"

V1_PATH = ROOT / "checkpoints/generator/best.pt"
V2_PATH = ROOT / "checkpoints/generator_v2/best.pt"

VAL_CSV = ROOT / "data/processed/validation1_preprocessed.csv"

OUTPUT_DIR = ROOT / "evaluation"


# ============================================================
# MODEL LOADING
# ============================================================

def load_style_model():

    checkpoint = torch.load(
        STYLE_PATH,
        map_location="cpu",
        weights_only=True
    )

    model = WriterStyleEncoder(
        num_writers=len(checkpoint["writer_to_label"]),
        embedding_dim=checkpoint["config"]["embedding_dim"]
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE).eval()

    for p in model.parameters():
        p.requires_grad_(False)

    return model


def load_crnn(vocabulary):

    checkpoint = torch.load(
        CRNN_PATH,
        map_location="cpu",
        weights_only=True
    )

    config = checkpoint["config"]

    model = CRNN(
        num_classes=len(vocabulary),
        hidden_size=config["hidden_size"],
        lstm_layers=config["lstm_layers"],
        dropout=config["dropout"]
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE).eval()

    for p in model.parameters():
        p.requires_grad_(False)

    return model


def load_generator(path, vocabulary):

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    model = ConditionalHandwritingCVAE(
        vocab_size=len(vocabulary),
        style_dim=256,
        latent_dim=64,
        embedding_dim=96,
        text_hidden_size=128,
        text_layers=2
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE).eval()

    print(
        f"Loaded {checkpoint['model_name']}, "
        f"epoch {checkpoint['epoch']}"
    )

    return model


# ============================================================
# METRIC HELPERS
# ============================================================

def calculate_wer(references, predictions):

    errors = 0
    total_words = 0

    for reference, prediction in zip(references, predictions):

        ref = reference.split()
        pred = prediction.split()

        errors += edit_distance(ref, pred)
        total_words += len(ref)

    return errors / max(total_words, 1)


def recognize(model, images, widths, vocabulary):

    log_probs = model(images)

    lengths = torch.div(
        widths.detach().cpu(),
        4,
        rounding_mode="floor"
    )

    return greedy_decode(
        log_probs,
        lengths,
        vocabulary
    )


def calculate_plain_l1(generated, target, widths):

    values = []

    for i in range(target.shape[0]):

        width = int(widths[i])

        values.append(
            (
                generated[i, :, :, :width]
                - target[i, :, :, :width]
            ).abs().mean().item()
        )

    return float(np.mean(values))


def calculate_sample_diversity(first, second, widths):

    values = []

    for i in range(first.shape[0]):

        width = int(widths[i])

        difference = (
            first[i, :, :, :width]
            - second[i, :, :, :width]
        ).abs().mean().item()

        values.append(difference)

    return float(np.mean(values))


def calculate_active_dimensions(q_mu, q_logvar, p_mu, p_logvar):

    q_var = torch.exp(q_logvar)
    p_var = torch.exp(p_logvar)

    per_dimension = 0.5 * (
        p_logvar
        - q_logvar
        + (q_var + (q_mu - p_mu).pow(2)) / p_var
        - 1.0
    ).mean(dim=0)

    active = int((per_dimension > 0.01).sum().item())

    return active, per_dimension.cpu().tolist()


def style_similarity(style_model, images, widths, reference_style):

    generated_style = extract_generated_style(
        style_model,
        images,
        widths
    )

    return F.cosine_similarity(
        generated_style,
        reference_style,
        dim=1
    ).cpu().tolist()


# ============================================================
# VISUALIZATION
# ============================================================

def save_comparison(samples):

    columns = [
        "Actual handwriting",
        "V1 prior",
        "V2 posterior",
        "V2 prior mean",
        "V2 prior sample 1",
        "V2 prior sample 2"
    ]

    rows = len(samples)

    fig, axes = plt.subplots(
        rows,
        len(columns),
        figsize=(24, rows * 3),
        squeeze=False
    )

    for i, item in enumerate(samples):

        images = [
            item["target"],
            item["v1"],
            item["v2_posterior"],
            item["v2_prior"],
            item["v2_sample1"],
            item["v2_sample2"]
        ]

        for j, image in enumerate(images):

            axes[i, j].imshow(
                image,
                cmap="gray",
                vmin=0,
                vmax=1,
                aspect="auto"
            )

            axes[i, j].set_title(
                columns[j],
                fontsize=9
            )

            axes[i, j].axis("off")

        axes[i, 0].set_ylabel(
            item["text"][:65],
            fontsize=8
        )

    plt.suptitle(
        "InkMorph Generator V1 vs V2",
        fontsize=16
    )

    plt.tight_layout()

    path = OUTPUT_DIR / "generator_v1_v2_comparison.png"

    plt.savefig(
        path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Comparison image:", path)


# ============================================================
# MAIN EVALUATION
# ============================================================

@torch.inference_mode()
def main():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.manual_seed(42)

    vocabulary = CharacterVocabulary.load()

    style_model = load_style_model()

    recognizer = load_crnn(vocabulary)

    generator_v1 = load_generator(
        V1_PATH,
        vocabulary
    )

    generator_v2 = load_generator(
        V2_PATH,
        vocabulary
    )

    dataset, loader = create_episode_loader(
        csv_path=VAL_CSV,
        vocabulary=vocabulary,
        num_references=5,
        batch_size=2,
        training=False,
        shuffle=False,
        mode="cross_form",
        seed=42
    )

    print("\nEvaluation writers:", len(dataset.eligible_writers))

    names = [
        "actual",
        "v1",
        "v2_posterior",
        "v2_prior",
        "v2_sample1",
        "v2_sample2"
    ]

    predictions = {name: [] for name in names}

    all_references = []

    style_values = {
        "actual": [],
        "v1": [],
        "v2": []
    }

    sample_diversity = []

    v2_prior_l1 = []
    v2_posterior_l1 = []

    kl_dimensions = []

    records = []
    preview_samples = []

    for batch_index, batch in enumerate(loader):

        print(
            f"Evaluating {batch_index + 1}/{len(loader)}"
        )

        tokens = batch["text_tokens"].to(DEVICE)

        text_lengths = batch["text_lengths"]

        targets = batch["target_images"].to(DEVICE)

        widths = batch["target_widths"].to(DEVICE)

        content, content_widths = render_content_batch(
            batch["texts"]
        )

        content = content.to(DEVICE)

        content_widths = content_widths.to(DEVICE)

        reference_style = extract_reference_style(
            style_model,
            batch["support_images"],
            batch["support_widths"]
        )

        common = {

            "content_images": content,

            "content_widths": content_widths,

            "tokens": tokens,

            "text_lengths": text_lengths,

            "style_embedding": reference_style,

            "target_widths": widths

        }

        # ----------------------------------------------------
        # V1 DETERMINISTIC PRIOR
        # ----------------------------------------------------

        v1_result = generator_v1.generate(
            **common,
            sample=False
        )

        v1_image = v1_result["reconstruction"]

        # ----------------------------------------------------
        # V2 POSTERIOR
        # ----------------------------------------------------

        v2_posterior_result = generator_v2(
            **common,
            target_images=targets,
            sample_posterior=False
        )

        v2_posterior = v2_posterior_result[
            "reconstruction"
        ]

        # ----------------------------------------------------
        # V2 DETERMINISTIC PRIOR
        # ----------------------------------------------------

        v2_prior_result = generator_v2.generate(
            **common,
            sample=False
        )

        v2_prior = v2_prior_result[
            "reconstruction"
        ]

        # ----------------------------------------------------
        # V2 STOCHASTIC PRIOR SAMPLES
        # ----------------------------------------------------

        sample1 = generator_v2.generate(
            **common,
            sample=True
        )["reconstruction"]

        sample2 = generator_v2.generate(
            **common,
            sample=True
        )["reconstruction"]

        # ----------------------------------------------------
        # RECOGNITION
        # ----------------------------------------------------

        batch_outputs = {

            "actual": targets,

            "v1": v1_image,

            "v2_posterior": v2_posterior,

            "v2_prior": v2_prior,

            "v2_sample1": sample1,

            "v2_sample2": sample2

        }

        for name, image in batch_outputs.items():

            predictions[name].extend(
                recognize(
                    recognizer,
                    image,
                    widths,
                    vocabulary
                )
            )

        all_references.extend(
            batch["texts"]
        )

        # ----------------------------------------------------
        # STYLE EVALUATION
        # ----------------------------------------------------

        style_values["actual"].extend(
            style_similarity(
                style_model,
                targets,
                widths,
                reference_style
            )
        )

        style_values["v1"].extend(
            style_similarity(
                style_model,
                v1_image,
                widths,
                reference_style
            )
        )

        style_values["v2"].extend(
            style_similarity(
                style_model,
                v2_prior,
                widths,
                reference_style
            )
        )

        # ----------------------------------------------------
        # RECONSTRUCTION AND DIVERSITY
        # ----------------------------------------------------

        v2_prior_l1.extend([
            calculate_plain_l1(
                v2_prior[i:i+1],
                targets[i:i+1],
                widths[i:i+1]
            )
            for i in range(len(widths))
        ])

        v2_posterior_l1.extend([
            calculate_plain_l1(
                v2_posterior[i:i+1],
                targets[i:i+1],
                widths[i:i+1]
            )
            for i in range(len(widths))
        ])

        sample_diversity.append(
            calculate_sample_diversity(
                sample1,
                sample2,
                widths
            )
        )

        active, dimensions = calculate_active_dimensions(
            v2_posterior_result["posterior_mu"],
            v2_posterior_result["posterior_logvar"],
            v2_posterior_result["prior_mu"],
            v2_posterior_result["prior_logvar"]
        )

        kl_dimensions.append(active)

        # ----------------------------------------------------
        # SAVE ROWS
        # ----------------------------------------------------

        for i in range(len(widths)):

            records.append({

                "writer_id": batch["writer_ids"][i],

                "target_line_id": batch["target_line_ids"][i],

                "reference_text": batch["texts"][i],

                **{
                    f"{name}_prediction": predictions[name][-len(widths) + i]
                    for name in names
                }

            })

            if len(preview_samples) < 10:

                width = int(widths[i])

                def array(image):

                    return (
                        image[i, 0, :, :width]
                        .cpu()
                        .numpy()
                    )

                preview_samples.append({

                    "text": batch["texts"][i],

                    "target": array(targets),

                    "v1": array(v1_image),

                    "v2_posterior": array(v2_posterior),

                    "v2_prior": array(v2_prior),

                    "v2_sample1": array(sample1),

                    "v2_sample2": array(sample2)

                })

    # --------------------------------------------------------
    # FINAL METRICS
    # --------------------------------------------------------

    results = {}

    for name in names:

        cer = calculate_cer(
            all_references,
            predictions[name]
        )

        wer = calculate_wer(
            all_references,
            predictions[name]
        )

        results[name] = {
            "CER": cer,
            "WER": wer
        }

    report = {

        "protocol": "strict_cross_form_five_shot",

        "writers": len(dataset.eligible_writers),

        "episodes": len(records),

        "recognition": results,

        "style_cosine_similarity": {

            key: float(np.mean(value))

            for key, value in style_values.items()

        },

        "v2_prior_plain_l1": float(np.mean(v2_prior_l1)),

        "v2_posterior_plain_l1": float(np.mean(v2_posterior_l1)),

        "v2_prior_sample_diversity": float(
            np.mean(sample_diversity)
        ),

        "v2_active_kl_dimensions": float(
            np.mean(kl_dimensions)
        ),

        "width_mode": "oracle_target_width"

    }

    # --------------------------------------------------------
    # SAVE REPORTS
    # --------------------------------------------------------

    with (
        OUTPUT_DIR / "generator_v1_v2_report.json"
    ).open("w", encoding="utf-8") as f:

        json.dump(
            report,
            f,
            indent=4
        )

    with (
        OUTPUT_DIR / "generator_v1_v2_predictions.csv"
    ).open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=records[0].keys()
        )

        writer.writeheader()

        writer.writerows(records)

    save_comparison(preview_samples)

    # --------------------------------------------------------
    # PRINT REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 65)

    print("GENERATOR V1 VS V2")

    print("=" * 65)

    print("Writers:", len(dataset.eligible_writers))

    print("Episodes:", len(records))

    print("\nRECOGNITION")

    for name, metrics in results.items():

        print(
            f"{name:16s} "
            f"CER={metrics['CER']:.4%} "
            f"WER={metrics['WER']:.4%}"
        )

    print("\nSTYLE COSINE SIMILARITY")

    for key, value in style_values.items():

        print(
            key,
            f"{np.mean(value):.5f}"
        )

    print("\nRECONSTRUCTION")

    print(
        "V2 prior:",
        np.mean(v2_prior_l1)
    )

    print(
        "V2 posterior:",
        np.mean(v2_posterior_l1)
    )

    print("\nLATENT")

    print(
        "Prior sample diversity:",
        np.mean(sample_diversity)
    )

    print(
        "Active KL dimensions:",
        np.mean(kl_dimensions),
        "/ 64"
    )

    print("\nSaved evaluation report.")

    print("=" * 65)


if __name__ == "__main__":
    main()
