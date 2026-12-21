
from pathlib import Path
import sys
import json

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.style_encoder import WriterStyleEncoder
from models.conditional_cvae import ConditionalHandwritingCVAE

from training.data_loader import CharacterVocabulary
from training.episodes import create_episode_loader
from training.generator_losses import extract_reference_style
from generation.content_renderer import render_content_batch


# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = torch.device("cuda")

STYLE_PATH = ROOT / "checkpoints/style_encoder/best.pt"

GENERATOR_PATH = ROOT / "checkpoints/generator_v2/best.pt"

VAL_CSV = ROOT / "data/processed/validation2_preprocessed.csv"

OUTPUT_DIR = ROOT / "evaluation"

SAMPLES_PER_EPISODE = 8

MAX_BATCHES = 4

PERTURBATION_SCALES = [0.25, 0.5, 1.0, 2.0]


# ============================================================
# LOAD MODELS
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

    print("Checkpoint epoch:", checkpoint["epoch"])

    return model


# ============================================================
# IMAGE DIFFERENCE
# ============================================================

def masked_image_difference(first, second, widths):

    differences = []

    for i in range(first.shape[0]):

        width = int(widths[i].item())

        difference = (
            first[i, :, :, :width]
            - second[i, :, :, :width]
        ).abs().mean()

        differences.append(difference.item())

    return differences


def pairwise_diversity(images, widths):

    # images: N x B x 1 x 64 x W

    values = []

    sample_count = images.shape[0]

    batch_size = images.shape[1]

    for b in range(batch_size):

        sample_differences = []

        width = int(widths[b].item())

        for i in range(sample_count):

            for j in range(i + 1, sample_count):

                difference = (
                    images[i, b, :, :, :width]
                    - images[j, b, :, :, :width]
                ).abs().mean()

                sample_differences.append(
                    difference.item()
                )

        values.append(
            float(np.mean(sample_differences))
        )

    return values


# ============================================================
# VISUALIZATION
# ============================================================

def save_preview(previews):

    columns = [
        "Prior mean",
        "Prior sample 1",
        "Prior sample 2",
        "Random perturbation"
    ]

    fig, axes = plt.subplots(
        len(previews),
        4,
        figsize=(20, len(previews) * 3),
        squeeze=False
    )

    for i, item in enumerate(previews):

        images = [
            item["mean"],
            item["sample1"],
            item["sample2"],
            item["perturbed"]
        ]

        for j, image in enumerate(images):

            axes[i, j].imshow(
                image,
                cmap="gray",
                vmin=0,
                vmax=1,
                aspect="auto"
            )

            axes[i, j].set_title(columns[j])

            axes[i, j].axis("off")

        axes[i, 0].set_ylabel(
            item["text"][:65],
            fontsize=8
        )

    plt.suptitle(
        "InkMorph V2 - Latent Space Diagnostics",
        fontsize=15
    )

    plt.tight_layout()

    path = OUTPUT_DIR / "latent_usage_diagnostics.png"

    plt.savefig(
        path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Preview saved:", path)


# ============================================================
# MAIN
# ============================================================

@torch.inference_mode()
def main():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.manual_seed(1234)

    np.random.seed(1234)

    torch.cuda.reset_peak_memory_stats()

    print("=" * 65)
    print("INKMORPH LATENT UTILIZATION DIAGNOSTICS")
    print("=" * 65)

    vocabulary = CharacterVocabulary.load()

    style_model = load_style_encoder()

    generator = load_generator(vocabulary)

    # --------------------------------------------------------
    # VALIDATION 2 EPISODES
    # --------------------------------------------------------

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

    print("Unseen writers:", len(dataset.eligible_writers))

    # --------------------------------------------------------
    # RESULT STORAGE
    # --------------------------------------------------------

    prior_std_values = []

    active_dimensions = []

    kl_values = []

    prior_diversity_values = []

    perturbation_results = {
        scale: []
        for scale in PERTURBATION_SCALES
    }

    previews = []

    episode_count = 0

    # --------------------------------------------------------
    # DIAGNOSTIC LOOP
    # --------------------------------------------------------

    for batch_index, batch in enumerate(loader):

        if batch_index >= MAX_BATCHES:
            break

        print(
            f"\nBatch {batch_index + 1}/{MAX_BATCHES}"
        )

        tokens = batch["text_tokens"].to(DEVICE)

        text_lengths = batch["text_lengths"]

        targets = batch["target_images"].to(DEVICE)

        target_widths = batch["target_widths"].to(DEVICE)

        content, content_widths = render_content_batch(
            batch["texts"]
        )

        content = content.to(DEVICE)

        content_widths = content_widths.to(DEVICE)

        style = extract_reference_style(
            style_model,
            batch["support_images"],
            batch["support_widths"]
        )

        # ----------------------------------------------------
        # TEXT AND PRIOR
        # ----------------------------------------------------

        text_features, text_pooled, text_mask = (
            generator.text_encoder(
                tokens,
                text_lengths
            )
        )

        p_mu, p_logvar = generator.prior(
            text_pooled,
            style
        )

        p_std = torch.exp(
            0.5 * p_logvar
        )

        prior_std_values.append(
            p_std.cpu().numpy()
        )

        # ----------------------------------------------------
        # POSTERIOR DIAGNOSTICS
        # ----------------------------------------------------

        target_features = generator.encode_target_image(
            targets,
            target_widths
        )

        q_mu, q_logvar = generator.posterior(
            target_features,
            text_pooled,
            style
        )

        q_var = torch.exp(q_logvar)

        p_var = torch.exp(p_logvar)

        per_dimension_kl = 0.5 * (

            p_logvar
            - q_logvar

            + (
                q_var
                + (q_mu - p_mu).pow(2)
            ) / p_var

            - 1.0

        ).mean(dim=0)

        kl_values.append(
            per_dimension_kl.sum().item()
        )

        active = int(
            (per_dimension_kl > 0.01).sum().item()
        )

        active_dimensions.append(active)

        # ----------------------------------------------------
        # BUILD CONTENT FEATURES
        # ----------------------------------------------------

        content_features = generator.align_content_features(

            content,

            content_widths,

            target_widths,

            targets.shape[-1]

        )

        content_features = generator.apply_cross_attention(

            content_features,

            text_features,

            text_mask

        )

        # ----------------------------------------------------
        # PRIOR MEAN
        # ----------------------------------------------------

        prior_mean = generator.decoder(
            content_features,
            style,
            p_mu
        )

        # ----------------------------------------------------
        # EIGHT PRIOR SAMPLES
        # ----------------------------------------------------

        generated_samples = []

        for sample_index in range(
            SAMPLES_PER_EPISODE
        ):

            latent = generator.reparameterize(
                p_mu,
                p_logvar
            )

            image = generator.decoder(
                content_features,
                style,
                latent
            )

            generated_samples.append(image)

        generated_samples = torch.stack(
            generated_samples,
            dim=0
        )

        diversity = pairwise_diversity(
            generated_samples,
            target_widths
        )

        prior_diversity_values.extend(diversity)

        # ----------------------------------------------------
        # CONTROLLED LATENT INTERVENTIONS
        # ----------------------------------------------------

        random_direction = torch.randn_like(p_mu)

        intervention_images = {}

        for scale in PERTURBATION_SCALES:

            perturbed_latent = (
                p_mu + scale * random_direction
            )

            perturbed_image = generator.decoder(
                content_features,
                style,
                perturbed_latent
            )

            differences = masked_image_difference(
                perturbed_image,
                prior_mean,
                target_widths
            )

            perturbation_results[scale].extend(
                differences
            )

            intervention_images[scale] = perturbed_image

        # ----------------------------------------------------
        # VISUAL PREVIEW
        # ----------------------------------------------------

        for i in range(targets.shape[0]):

            if len(previews) >= 8:
                break

            width = int(target_widths[i].item())

            def to_array(image):

                return (
                    image[i, 0, :, :width]
                    .cpu()
                    .numpy()
                )

            previews.append({

                "text": batch["texts"][i],

                "mean": to_array(prior_mean),

                "sample1": to_array(
                    generated_samples[0]
                ),

                "sample2": to_array(
                    generated_samples[1]
                ),

                "perturbed": to_array(
                    intervention_images[1.0]
                )

            })

        episode_count += targets.shape[0]

    # --------------------------------------------------------
    # AGGREGATE METRICS
    # --------------------------------------------------------

    all_std = np.concatenate(
        prior_std_values,
        axis=0
    )

    dimension_std = all_std.mean(axis=0)

    mean_prior_std = float(
        all_std.mean()
    )

    active_prior_std_005 = int(
        (dimension_std > 0.05).sum()
    )

    active_prior_std_01 = int(
        (dimension_std > 0.10).sum()
    )

    mean_prior_diversity = float(
        np.mean(prior_diversity_values)
    )

    mean_active_dimensions = float(
        np.mean(active_dimensions)
    )

    perturbation_summary = {

        str(scale): float(np.mean(values))

        for scale, values in perturbation_results.items()

    }

    report = {

        "checkpoint": "generator_v2/best.pt",

        "evaluated_episodes": episode_count,

        "latent_dimensions": 64,

        "mean_prior_standard_deviation": mean_prior_std,

        "mean_prior_std_per_dimension": dimension_std.tolist(),

        "prior_dimensions_std_above_0.05": active_prior_std_005,

        "prior_dimensions_std_above_0.10": active_prior_std_01,

        "mean_conditional_kl": float(
            np.mean(kl_values)
        ),

        "mean_active_kl_dimensions": mean_active_dimensions,

        "mean_eight_sample_diversity": mean_prior_diversity,

        "controlled_latent_perturbation": perturbation_summary

    }

    # --------------------------------------------------------
    # SAVE OUTPUTS
    # --------------------------------------------------------

    with (
        OUTPUT_DIR / "latent_usage_diagnostics.json"
    ).open("w", encoding="utf-8") as f:

        json.dump(report, f, indent=4)

    save_preview(previews)

    # --------------------------------------------------------
    # DISPLAY REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("LATENT UTILIZATION REPORT")
    print("=" * 65)

    print("Evaluated episodes:", episode_count)

    print(
        "Mean prior standard deviation:",
        f"{mean_prior_std:.6f}"
    )

    print(
        "Prior dimensions with std > 0.05:",
        active_prior_std_005,
        "/ 64"
    )

    print(
        "Prior dimensions with std > 0.10:",
        active_prior_std_01,
        "/ 64"
    )

    print(
        "Mean conditional KL:",
        f"{np.mean(kl_values):.6f}"
    )

    print(
        "Mean active KL dimensions:",
        f"{mean_active_dimensions:.2f}",
        "/ 64"
    )

    print(
        "Eight-sample diversity:",
        f"{mean_prior_diversity:.6f}"
    )

    print("\nCONTROLLED LATENT PERTURBATIONS")

    for scale, value in perturbation_summary.items():

        print(
            f"Scale {scale}: {value:.6f}"
        )

    memory = (
        torch.cuda.max_memory_allocated()
        / 1024**3
    )

    print("\nGPU memory:", f"{memory:.3f} GB")

    print(
        "\nReport:",
        OUTPUT_DIR / "latent_usage_diagnostics.json"
    )

    print("=" * 65)


if __name__ == "__main__":
    main()
