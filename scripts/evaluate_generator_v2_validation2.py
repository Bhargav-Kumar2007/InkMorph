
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

from training.metrics import (
    greedy_decode,
    calculate_cer,
    edit_distance
)

from training.generator_losses import (
    extract_reference_style,
    extract_generated_style
)

from generation.content_renderer import render_content_batch


# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = torch.device("cuda")

STYLE_PATH = ROOT / "checkpoints/style_encoder/best.pt"

CRNN_PATH = ROOT / "checkpoints/crnn/best.pt"

GENERATOR_PATH = ROOT / "checkpoints/generator_v2/best.pt"

VAL_CSV = ROOT / "data/processed/validation2_preprocessed.csv"

OUTPUT_DIR = ROOT / "evaluation"

BATCH_SIZE = 2


# ============================================================
# MODEL LOADING
# ============================================================

def load_style_encoder():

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


def load_generator(vocabulary):

    checkpoint = torch.load(
        GENERATOR_PATH,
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

    print("Generator checkpoint epoch:", checkpoint["epoch"])

    print(
        "Best validation score:",
        checkpoint["best_validation_score"]
    )

    return model


# ============================================================
# METRIC HELPERS
# ============================================================

def calculate_wer(references, predictions):

    total_errors = 0

    total_words = 0

    for reference, prediction in zip(
        references,
        predictions
    ):

        total_errors += edit_distance(
            reference.split(),
            prediction.split()
        )

        total_words += len(reference.split())

    return total_errors / max(total_words, 1)


def recognize(model, images, widths, vocabulary):

    log_probs = model(images)

    input_lengths = torch.div(
        widths.detach().cpu(),
        4,
        rounding_mode="floor"
    )

    return greedy_decode(
        log_probs,
        input_lengths,
        vocabulary
    )


def per_sample_l1(generated, targets, widths):

    values = []

    for i in range(targets.shape[0]):

        width = int(widths[i].item())

        difference = (
            generated[i, :, :, :width]
            - targets[i, :, :, :width]
        ).abs()

        values.append(
            difference.mean().item()
        )

    return values


def per_sample_diversity(first, second, widths):

    values = []

    for i in range(first.shape[0]):

        width = int(widths[i].item())

        difference = (
            first[i, :, :, :width]
            - second[i, :, :, :width]
        ).abs()

        values.append(
            difference.mean().item()
        )

    return values


def latent_diagnostics(result):

    q_mu = result["posterior_mu"]

    q_logvar = result["posterior_logvar"]

    p_mu = result["prior_mu"]

    p_logvar = result["prior_logvar"]

    q_var = torch.exp(q_logvar)

    p_var = torch.exp(p_logvar)

    per_dim_kl = 0.5 * (
        p_logvar
        - q_logvar
        + (q_var + (q_mu - p_mu).pow(2)) / p_var
        - 1.0
    ).mean(dim=0)

    total_kl = per_dim_kl.sum().item()

    active_dimensions = int(
        (per_dim_kl > 0.01).sum().item()
    )

    return total_kl, active_dimensions


# ============================================================
# VISUALIZATION
# ============================================================

def save_preview(samples):

    columns = [
        "Actual handwriting",
        "V2 posterior",
        "V2 prior mean",
        "V2 prior sample 1",
        "V2 prior sample 2"
    ]

    fig, axes = plt.subplots(
        len(samples),
        len(columns),
        figsize=(22, len(samples) * 2.8),
        squeeze=False
    )

    for i, item in enumerate(samples):

        images = [
            item["target"],
            item["posterior"],
            item["prior"],
            item["sample1"],
            item["sample2"]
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
        "InkMorph V2 — Independent Validation 2",
        fontsize=15
    )

    plt.tight_layout()

    path = (
        OUTPUT_DIR
        / "generator_v2_validation2_preview.png"
    )

    plt.savefig(
        path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Preview saved:", path)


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

    torch.cuda.reset_peak_memory_stats()

    print("=" * 65)
    print("INKMORPH GENERATOR V2 - VALIDATION 2")
    print("=" * 65)

    print("GPU:", torch.cuda.get_device_name(0))

    # --------------------------------------------------------
    # LOAD MODELS
    # --------------------------------------------------------

    vocabulary = CharacterVocabulary.load()

    style_model = load_style_encoder()

    recognizer = load_crnn(vocabulary)

    generator = load_generator(vocabulary)

    # --------------------------------------------------------
    # CROSS-FORM DATASET
    # --------------------------------------------------------

    dataset, loader = create_episode_loader(

        csv_path=VAL_CSV,

        vocabulary=vocabulary,

        num_references=5,

        batch_size=BATCH_SIZE,

        training=False,

        shuffle=False,

        mode="cross_form",

        seed=42

    )

    print("\nUnseen writers:", len(dataset.eligible_writers))

    print("Episodes:", len(dataset))

    # --------------------------------------------------------
    # STORAGE
    # --------------------------------------------------------

    names = [
        "actual",
        "posterior",
        "prior",
        "sample1",
        "sample2"
    ]

    all_predictions = {
        name: [] for name in names
    }

    all_references = []

    style_scores = {
        "actual": [],
        "prior": []
    }

    prior_l1 = []

    posterior_l1 = []

    diversity = []

    kl_values = []

    active_dimensions = []

    records = []

    preview_samples = []

    # --------------------------------------------------------
    # EVALUATION LOOP
    # --------------------------------------------------------

    for batch_index, batch in enumerate(loader):

        print(
            f"Evaluating {batch_index + 1}/{len(loader)}"
        )

        tokens = batch["text_tokens"].to(DEVICE)

        text_lengths = batch["text_lengths"]

        targets = batch["target_images"].to(DEVICE)

        widths = batch["target_widths"].to(DEVICE)

        content_images, content_widths = render_content_batch(
            batch["texts"]
        )

        content_images = content_images.to(DEVICE)

        content_widths = content_widths.to(DEVICE)

        reference_style = extract_reference_style(
            style_model,
            batch["support_images"],
            batch["support_widths"]
        )

        inputs = {

            "content_images": content_images,

            "content_widths": content_widths,

            "tokens": tokens,

            "text_lengths": text_lengths,

            "style_embedding": reference_style,

            "target_widths": widths

        }

        # ----------------------------------------------------
        # POSTERIOR RECONSTRUCTION
        # ----------------------------------------------------

        posterior_result = generator(
            **inputs,
            target_images=targets,
            sample_posterior=False
        )

        posterior = posterior_result["reconstruction"]

        # ----------------------------------------------------
        # PRIOR MEAN
        # ----------------------------------------------------

        prior_result = generator.generate(
            **inputs,
            sample=False
        )

        prior = prior_result["reconstruction"]

        # ----------------------------------------------------
        # STOCHASTIC PRIOR SAMPLES
        # ----------------------------------------------------

        sample1 = generator.generate(
            **inputs,
            sample=True
        )["reconstruction"]

        sample2 = generator.generate(
            **inputs,
            sample=True
        )["reconstruction"]

        # ----------------------------------------------------
        # RECOGNITION
        # ----------------------------------------------------

        output_images = {

            "actual": targets,

            "posterior": posterior,

            "prior": prior,

            "sample1": sample1,

            "sample2": sample2

        }

        for name, images in output_images.items():

            predictions = recognize(
                recognizer,
                images,
                widths,
                vocabulary
            )

            all_predictions[name].extend(predictions)

        all_references.extend(batch["texts"])

        # ----------------------------------------------------
        # STYLE SIMILARITY
        # ----------------------------------------------------

        actual_style = extract_generated_style(
            style_model,
            targets,
            widths
        )

        prior_style = extract_generated_style(
            style_model,
            prior,
            widths
        )

        style_scores["actual"].extend(
            F.cosine_similarity(
                actual_style,
                reference_style,
                dim=1
            ).cpu().tolist()
        )

        style_scores["prior"].extend(
            F.cosine_similarity(
                prior_style,
                reference_style,
                dim=1
            ).cpu().tolist()
        )

        # ----------------------------------------------------
        # RECONSTRUCTION
        # ----------------------------------------------------

        prior_l1.extend(
            per_sample_l1(
                prior,
                targets,
                widths
            )
        )

        posterior_l1.extend(
            per_sample_l1(
                posterior,
                targets,
                widths
            )
        )

        diversity.extend(
            per_sample_diversity(
                sample1,
                sample2,
                widths
            )
        )

        # ----------------------------------------------------
        # LATENT DIAGNOSTICS
        # ----------------------------------------------------

        total_kl, active = latent_diagnostics(
            posterior_result
        )

        kl_values.append(total_kl)

        active_dimensions.append(active)

        # ----------------------------------------------------
        # RECORD RESULTS
        # ----------------------------------------------------

        batch_predictions = {
            name: all_predictions[name][-len(widths):]
            for name in names
        }

        for i in range(len(widths)):

            records.append({

                "writer_id": batch["writer_ids"][i],

                "target_line_id": batch["target_line_ids"][i],

                "target_form_id": batch["target_form_ids"][i],

                "text": batch["texts"][i],

                **{
                    f"{name}_prediction":
                    batch_predictions[name][i]
                    for name in names
                },

                "actual_style_similarity":
                    style_scores["actual"][-len(widths) + i],

                "prior_style_similarity":
                    style_scores["prior"][-len(widths) + i],

                "prior_l1":
                    prior_l1[-len(widths) + i],

                "posterior_l1":
                    posterior_l1[-len(widths) + i],

                "prior_sample_diversity":
                    diversity[-len(widths) + i]

            })

            if len(preview_samples) < 10:

                width = int(widths[i].item())

                def to_array(image):

                    return (
                        image[i, 0, :, :width]
                        .cpu()
                        .numpy()
                    )

                preview_samples.append({

                    "text": batch["texts"][i],

                    "target": to_array(targets),

                    "posterior": to_array(posterior),

                    "prior": to_array(prior),

                    "sample1": to_array(sample1),

                    "sample2": to_array(sample2)

                })

    # --------------------------------------------------------
    # GLOBAL METRICS
    # --------------------------------------------------------

    recognition = {}

    for name in names:

        recognition[name] = {

            "CER": calculate_cer(
                all_references,
                all_predictions[name]
            ),

            "WER": calculate_wer(
                all_references,
                all_predictions[name]
            )

        }

    report = {

        "protocol": "validation2_strict_cross_form_five_shot",

        "writers": len(dataset.eligible_writers),

        "episodes": len(records),

        "recognition": recognition,

        "actual_style_similarity": float(
            np.mean(style_scores["actual"])
        ),

        "prior_style_similarity": float(
            np.mean(style_scores["prior"])
        ),

        "prior_l1": float(np.mean(prior_l1)),

        "posterior_l1": float(np.mean(posterior_l1)),

        "prior_sample_diversity": float(
            np.mean(diversity)
        ),

        "conditional_kl": float(
            np.mean(kl_values)
        ),

        "active_dimensions": float(
            np.mean(active_dimensions)
        ),

        "latent_dimensions": 64,

        "width_mode": "oracle_target_width"

    }

    # --------------------------------------------------------
    # SAVE REPORT
    # --------------------------------------------------------

    with (
        OUTPUT_DIR / "generator_v2_validation2_report.json"
    ).open("w", encoding="utf-8") as f:

        json.dump(report, f, indent=4)

    with (
        OUTPUT_DIR / "generator_v2_validation2_predictions.csv"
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

    save_preview(preview_samples)

    # --------------------------------------------------------
    # DISPLAY
    # --------------------------------------------------------

    print("\n" + "=" * 65)

    print("VALIDATION 2 RESULTS")

    print("=" * 65)

    print("Writers:", len(dataset.eligible_writers))

    print("Episodes:", len(records))

    print("\nCRNN RECOGNITION")

    for name, metrics in recognition.items():

        print(
            f"{name:12s} "
            f"CER={metrics['CER']:.4%} "
            f"WER={metrics['WER']:.4%}"
        )

    print("\nSTYLE SIMILARITY")

    print(
        "Actual:",
        f"{report['actual_style_similarity']:.5f}"
    )

    print(
        "Generated prior:",
        f"{report['prior_style_similarity']:.5f}"
    )

    print("\nRECONSTRUCTION")

    print("Prior L1:", report["prior_l1"])

    print("Posterior L1:", report["posterior_l1"])

    print("\nLATENT DIAGNOSTICS")

    print(
        "Conditional KL:",
        report["conditional_kl"]
    )

    print(
        "Active dimensions:",
        report["active_dimensions"],
        "/ 64"
    )

    print(
        "Prior sample diversity:",
        report["prior_sample_diversity"]
    )

    print("\nGPU MEMORY")

    print(
        torch.cuda.max_memory_allocated()
        / 1024**3,
        "GB"
    )

    print("\nReports saved to:", OUTPUT_DIR)

    print("\nVALIDATION 2 COMPLETED")

    print("=" * 65)


if __name__ == "__main__":
    main()
