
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


# ==================================================
# IMPORTS
# ==================================================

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

from generation.content_renderer import render_content_batch


# ==================================================
# CONFIGURATION
# ==================================================

DEVICE = torch.device("cuda")

BATCH_SIZE = 2

STYLE_CHECKPOINT = ROOT / "checkpoints/style_encoder/best.pt"

GENERATOR_CHECKPOINT = ROOT / "checkpoints/generator/best.pt"

CRNN_CHECKPOINT = ROOT / "checkpoints/crnn/best.pt"

VALIDATION_CSV = (
    ROOT / "data/processed/validation1_preprocessed.csv"
)

OUTPUT_DIR = ROOT / "evaluation"


# ==================================================
# LOAD STYLE ENCODER
# ==================================================

def load_style_encoder():

    checkpoint = torch.load(
        STYLE_CHECKPOINT,
        map_location="cpu",
        weights_only=True
    )

    config = checkpoint["config"]

    writer_mapping = checkpoint["writer_to_label"]

    model = WriterStyleEncoder(
        num_writers=len(writer_mapping),
        embedding_dim=config["embedding_dim"]
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE)
    model.eval()

    for parameter in model.parameters():
        parameter.requires_grad_(False)

    print("Style encoder loaded.")

    return model


# ==================================================
# LOAD GENERATOR
# ==================================================

def load_generator(vocabulary):

    checkpoint = torch.load(
        GENERATOR_CHECKPOINT,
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

    model = model.to(DEVICE)
    model.eval()

    print("Generator checkpoint epoch:", checkpoint["epoch"])

    print(
        "Best validation prior loss:",
        checkpoint["best_validation_loss"]
    )

    return model


# ==================================================
# LOAD CRNN RECOGNIZER
# ==================================================

def load_recognizer(vocabulary):

    checkpoint = torch.load(
        CRNN_CHECKPOINT,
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

    model = model.to(DEVICE)
    model.eval()

    print("CRNN recognizer loaded.")

    return model


# ==================================================
# EXTRACT FIVE-SHOT WRITER EMBEDDING
# ==================================================

@torch.inference_mode()
def extract_writer_style(
    style_model,
    batch
):

    support = batch["support_images"]

    widths = batch["support_widths"]

    B, K, C, H, W = support.shape

    support = support.reshape(
        B * K,
        C,
        H,
        W
    ).to(DEVICE)

    widths = widths.reshape(-1).to(DEVICE)

    embeddings = style_model.encode(
        support,
        widths
    )

    embeddings = embeddings.reshape(
        B,
        K,
        -1
    )

    aggregated = embeddings.mean(dim=1)

    return F.normalize(
        aggregated,
        p=2,
        dim=1
    )


# ==================================================
# MASKED RECONSTRUCTION ERROR
# ==================================================

def per_sample_l1(
    generated,
    target,
    valid_widths
):

    errors = []

    for i in range(target.shape[0]):

        width = int(valid_widths[i].item())

        difference = (
            generated[i, :, :, :width]
            -
            target[i, :, :, :width]
        ).abs()

        errors.append(
            difference.mean().item()
        )

    return errors


# ==================================================
# GENERATION IMAGE CROPS FOR STYLE EVALUATION
# ==================================================

def crop_for_style(
    images,
    valid_widths,
    crop_width=512
):

    crops = []
    crop_lengths = []

    for i in range(images.shape[0]):

        width = int(valid_widths[i].item())

        # Centre crop for long generated lines.

        if width > crop_width:

            left = (
                width - crop_width
            ) // 2

            crop = images[
                i,
                :,
                :,
                left:left + crop_width
            ]

            valid = crop_width

        else:

            valid = width

            crop = torch.ones(
                1,
                64,
                crop_width,
                device=images.device,
                dtype=images.dtype
            )

            crop[
                :,
                :,
                :width
            ] = images[
                i,
                :,
                :,
                :width
            ]

        crops.append(crop)

        crop_lengths.append(valid)

    return (
        torch.stack(crops),
        torch.tensor(
            crop_lengths,
            device=images.device,
            dtype=torch.long
        )
    )


# ==================================================
# STYLE SIMILARITY
# ==================================================

@torch.inference_mode()
def calculate_style_similarity(
    style_model,
    generated,
    target_widths,
    reference_style
):

    generated_crops, widths = crop_for_style(
        generated,
        target_widths
    )

    generated_embeddings = style_model.encode(
        generated_crops,
        widths
    )

    similarities = F.cosine_similarity(
        generated_embeddings,
        reference_style,
        dim=1
    )

    return similarities


# ==================================================
# CRNN TEXT RECOGNITION
# ==================================================

@torch.inference_mode()
def recognize(
    recognizer,
    images,
    target_widths,
    vocabulary
):

    log_probs = recognizer(images)

    input_lengths = torch.div(
        target_widths.detach().cpu(),
        4,
        rounding_mode="floor"
    )

    return greedy_decode(
        log_probs,
        input_lengths,
        vocabulary
    )


# ==================================================
# WORD ERROR RATE
# ==================================================

def calculate_wer(references, predictions):

    total_errors = 0
    total_words = 0

    for reference, prediction in zip(
        references,
        predictions
    ):

        reference_words = reference.split()

        prediction_words = prediction.split()

        total_errors += edit_distance(
            reference_words,
            prediction_words
        )

        total_words += len(reference_words)

    if total_words == 0:
        return 0.0

    return total_errors / total_words


# ==================================================
# SAVE VISUAL COMPARISON
# ==================================================

def save_visual_comparison(samples):

    if not samples:
        raise RuntimeError("No visual samples collected")

    columns = [
        "Printed guide",
        "Actual handwriting",
        "Posterior reconstruction",
        "Prior mean",
        "Prior sample 1",
        "Prior sample 2"
    ]

    rows = len(samples)

    fig, axes = plt.subplots(
        rows,
        len(columns),
        figsize=(24, rows * 3.1),
        squeeze=False
    )

    for i, sample in enumerate(samples):

        images = [
            sample["content"],
            sample["target"],
            sample["posterior"],
            sample["prior_mean"],
            sample["prior_sample1"],
            sample["prior_sample2"]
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
            sample["text"][:70],
            fontsize=8
        )

    plt.suptitle(
        "InkMorph — Trained Generator Evaluation",
        fontsize=16
    )

    plt.tight_layout()

    path = OUTPUT_DIR / "generator_evaluation.png"

    plt.savefig(
        path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Visual comparison saved:", path)


# ==================================================
# MAIN EVALUATION
# ==================================================

@torch.inference_mode()
def main():

    if not torch.cuda.is_available():

        raise RuntimeError("CUDA unavailable")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.manual_seed(42)

    print("=" * 65)
    print("INKMORPH GENERATOR EVALUATION")
    print("=" * 65)

    print("GPU:", torch.cuda.get_device_name(0))

    torch.cuda.reset_peak_memory_stats()

    # ------------------------------------------------
    # LOAD MODELS
    # ------------------------------------------------

    vocabulary = CharacterVocabulary.load()

    style_model = load_style_encoder()

    generator = load_generator(vocabulary)

    recognizer = load_recognizer(vocabulary)

    # ------------------------------------------------
    # STRICT CROSS-FORM VALIDATION
    # ------------------------------------------------

    dataset, loader = create_episode_loader(

        csv_path=VALIDATION_CSV,

        vocabulary=vocabulary,

        num_references=5,

        batch_size=BATCH_SIZE,

        training=False,

        shuffle=False,

        mode="cross_form"

    )

    print("\nEvaluation writers:", len(dataset.eligible_writers))

    # ------------------------------------------------
    # METRIC STORAGE
    # ------------------------------------------------

    all_references = []

    posterior_predictions = []

    prior_predictions = []

    results = []

    posterior_errors = []

    prior_errors = []

    style_similarities = []

    latent_diversities = []

    visual_samples = []

    # ------------------------------------------------
    # EVALUATE EACH EPISODE
    # ------------------------------------------------

    for batch_index, batch in enumerate(loader):

        print(
            f"\nEvaluating batch "
            f"{batch_index + 1}/{len(loader)}"
        )

        # Text and target.

        tokens = batch["text_tokens"].to(DEVICE)

        text_lengths = batch["text_lengths"]

        targets = batch["target_images"].to(DEVICE)

        target_widths = batch["target_widths"].to(DEVICE)

        # Printed content guide.

        content_images, content_widths = render_content_batch(
            batch["texts"]
        )

        content_images = content_images.to(DEVICE)

        content_widths = content_widths.to(DEVICE)

        # Five-shot writer embedding.

        style_embedding = extract_writer_style(
            style_model,
            batch
        )

        common = {

            "content_images": content_images,

            "content_widths": content_widths,

            "tokens": tokens,

            "text_lengths": text_lengths,

            "style_embedding": style_embedding,

            "target_widths": target_widths

        }

        # ------------------------------------------------
        # POSTERIOR RECONSTRUCTION
        # ------------------------------------------------

        posterior_result = generator(

            **common,

            target_images=targets,

            sample_posterior=False

        )

        posterior = posterior_result[
            "reconstruction"
        ]

        # ------------------------------------------------
        # DETERMINISTIC PRIOR GENERATION
        # ------------------------------------------------

        prior_mean_result = generator.generate(

            **common,

            sample=False

        )

        prior_mean = prior_mean_result[
            "reconstruction"
        ]

        # ------------------------------------------------
        # TWO STOCHASTIC PRIOR SAMPLES
        # ------------------------------------------------

        prior_sample1_result = generator.generate(

            **common,

            sample=True

        )

        prior_sample1 = prior_sample1_result[
            "reconstruction"
        ]

        prior_sample2_result = generator.generate(

            **common,

            sample=True

        )

        prior_sample2 = prior_sample2_result[
            "reconstruction"
        ]

        # ------------------------------------------------
        # RECONSTRUCTION METRICS
        # ------------------------------------------------

        post_batch_errors = per_sample_l1(
            posterior,
            targets,
            target_widths
        )

        prior_batch_errors = per_sample_l1(
            prior_mean,
            targets,
            target_widths
        )

        posterior_errors.extend(
            post_batch_errors
        )

        prior_errors.extend(
            prior_batch_errors
        )

        # ------------------------------------------------
        # LATENT DIVERSITY
        # ------------------------------------------------

        for i in range(targets.shape[0]):

            width = int(target_widths[i].item())

            difference = (
                prior_sample1[i, :, :, :width]
                -
                prior_sample2[i, :, :, :width]
            ).abs().mean().item()

            latent_diversities.append(difference)

        # ------------------------------------------------
        # STYLE SIMILARITY
        # ------------------------------------------------

        similarities = calculate_style_similarity(
            style_model,
            prior_mean,
            target_widths,
            style_embedding
        )

        style_similarities.extend(
            similarities.cpu().tolist()
        )

        # ------------------------------------------------
        # CRNN RECOGNITION
        # ------------------------------------------------

        target_predictions = recognize(
            recognizer,
            targets,
            target_widths,
            vocabulary
        )

        post_predictions = recognize(
            recognizer,
            posterior,
            target_widths,
            vocabulary
        )

        prior_predictions_batch = recognize(
            recognizer,
            prior_mean,
            target_widths,
            vocabulary
        )

        all_references.extend(batch["texts"])

        posterior_predictions.extend(
            post_predictions
        )

        prior_predictions.extend(
            prior_predictions_batch
        )

        # ------------------------------------------------
        # RECORD PER-LINE RESULTS
        # ------------------------------------------------

        for i in range(targets.shape[0]):

            width = int(target_widths[i].item())

            natural_width = int(
                content_widths[i].item()
            )

            results.append({

                "writer_id": batch["writer_ids"][i],

                "target_line_id": batch["target_line_ids"][i],

                "target_form_id": batch["target_form_ids"][i],

                "text": batch["texts"][i],

                "target_crnn_prediction": target_predictions[i],

                "posterior_crnn_prediction": post_predictions[i],

                "prior_crnn_prediction": prior_predictions_batch[i],

                "posterior_l1": post_batch_errors[i],

                "prior_l1": prior_batch_errors[i],

                "style_cosine_similarity": similarities[i].item(),

                "prior_sample_diversity": latent_diversities[-targets.shape[0] + i],

                "target_width": width,

                "natural_content_width": natural_width

            })

            # Keep the first 8 samples for visualization.

            if len(visual_samples) < 8:

                def to_array(tensor, width):

                    return (
                        tensor[i, 0, :, :width]
                        .detach()
                        .cpu()
                        .numpy()
                    )

                visual_samples.append({

                    "text": batch["texts"][i],

                    "content": to_array(
                        content_images,
                        natural_width
                    ),

                    "target": to_array(
                        targets,
                        width
                    ),

                    "posterior": to_array(
                        posterior,
                        width
                    ),

                    "prior_mean": to_array(
                        prior_mean,
                        width
                    ),

                    "prior_sample1": to_array(
                        prior_sample1,
                        width
                    ),

                    "prior_sample2": to_array(
                        prior_sample2,
                        width
                    )

                })

    # ------------------------------------------------
    # GLOBAL METRICS
    # ------------------------------------------------

    posterior_cer = calculate_cer(
        all_references,
        posterior_predictions
    )

    prior_cer = calculate_cer(
        all_references,
        prior_predictions
    )

    target_crnn_predictions = [
        row["target_crnn_prediction"]
        for row in results
    ]

    target_cer = calculate_cer(
        all_references,
        target_crnn_predictions
    )

    posterior_wer = calculate_wer(
        all_references,
        posterior_predictions
    )

    prior_wer = calculate_wer(
        all_references,
        prior_predictions
    )

    target_wer = calculate_wer(
        all_references,
        target_crnn_predictions
    )

    mean_posterior_l1 = float(
        np.mean(posterior_errors)
    )

    mean_prior_l1 = float(
        np.mean(prior_errors)
    )

    mean_style_similarity = float(
        np.mean(style_similarities)
    )

    mean_latent_diversity = float(
        np.mean(latent_diversities)
    )

    # ------------------------------------------------
    # SAVE CSV
    # ------------------------------------------------

    csv_path = (
        OUTPUT_DIR
        / "generator_validation_predictions.csv"
    )

    with csv_path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=results[0].keys()
        )

        writer.writeheader()

        writer.writerows(results)

    # ------------------------------------------------
    # SAVE JSON REPORT
    # ------------------------------------------------

    report = {

        "evaluation_protocol": "strict_cross_form_five_shot",

        "writers": len(dataset.eligible_writers),

        "episodes": len(results),

        "posterior_l1": mean_posterior_l1,

        "prior_l1": mean_prior_l1,

        "target_crnn_cer": target_cer,

        "posterior_crnn_cer": posterior_cer,

        "prior_crnn_cer": prior_cer,

        "target_crnn_wer": target_wer,

        "posterior_crnn_wer": posterior_wer,

        "prior_crnn_wer": prior_wer,

        "style_cosine_similarity": mean_style_similarity,

        "prior_sample_diversity": mean_latent_diversity,

        "width_mode": "oracle_target_width",

        "note": (
            "Target widths are supplied from validation images "
            "to isolate handwriting synthesis quality. "
            "This is not an inference-time width prediction result."
        )

    }

    json_path = (
        OUTPUT_DIR
        / "generator_validation_report.json"
    )

    with json_path.open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            report,
            f,
            indent=4
        )

    # ------------------------------------------------
    # SAVE IMAGE GRID
    # ------------------------------------------------

    save_visual_comparison(
        visual_samples
    )

    # ------------------------------------------------
    # FINAL REPORT
    # ------------------------------------------------

    torch.cuda.synchronize()

    memory = (
        torch.cuda.max_memory_allocated()
        / 1024**3
    )

    print("\n" + "=" * 65)

    print("INKMORPH GENERATOR EVALUATION RESULTS")

    print("=" * 65)

    print("Writers:", len(dataset.eligible_writers))

    print("Episodes:", len(results))

    print("\nRECONSTRUCTION")

    print(f"Posterior L1: {mean_posterior_l1:.6f}")

    print(f"Prior L1: {mean_prior_l1:.6f}")

    print("\nHANDWRITING RECOGNITION")

    print(f"Actual target CER: {target_cer:.4%}")

    print(f"Posterior CER: {posterior_cer:.4%}")

    print(f"Prior CER: {prior_cer:.4%}")

    print(f"Actual target WER: {target_wer:.4%}")

    print(f"Posterior WER: {posterior_wer:.4%}")

    print(f"Prior WER: {prior_wer:.4%}")

    print("\nSTYLE")

    print(
        "Mean style cosine similarity:",
        f"{mean_style_similarity:.4f}"
    )

    print("\nLATENT DIVERSITY")

    print(
        "Mean difference between prior samples:",
        f"{mean_latent_diversity:.6f}"
    )

    print("\nGPU PEAK MEMORY")

    print(f"{memory:.3f} GB")

    print("\nVISUAL:", OUTPUT_DIR / "generator_evaluation.png")

    print("CSV:", csv_path)

    print("REPORT:", json_path)

    print("\nGENERATOR EVALUATION COMPLETED")

    print("=" * 65)


if __name__ == "__main__":
    main()
