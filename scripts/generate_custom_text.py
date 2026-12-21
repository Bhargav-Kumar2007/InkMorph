
from pathlib import Path
import sys
import json

import numpy as np
import torch
import torch.nn.functional as F

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


# ============================================================
# IMPORTS
# ============================================================

from models.style_encoder import WriterStyleEncoder
from models.width_predictor import HandwritingWidthPredictor
from models.conditional_cvae import ConditionalHandwritingCVAE
from models.crnn import CRNN

from training.data_loader import CharacterVocabulary
from training.episodes import create_episode_loader
from training.generator_losses import (
    extract_reference_style,
    extract_generated_style
)

from training.metrics import greedy_decode

from generation.content_renderer import render_content_batch


# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = torch.device("cuda")

CUSTOM_TEXT = (
    "Artificial intelligence is changing the way "
    "we learn, work, and communicate."
)

NUM_GENERATIONS = 3

RANDOM_SEED = 20261219

REFERENCE_CSV = (
    ROOT / "data/processed/validation2_preprocessed.csv"
)

STYLE_CHECKPOINT = (
    ROOT / "checkpoints/style_encoder/best.pt"
)

WIDTH_CHECKPOINT = (
    ROOT / "checkpoints/width_predictor/best.pt"
)

GENERATOR_CHECKPOINT = (
    ROOT / "checkpoints/generator_v2/best.pt"
)

CRNN_CHECKPOINT = (
    ROOT / "checkpoints/crnn/best.pt"
)

OUTPUT_DIR = (
    ROOT / "outputs/custom_generation"
)


# ============================================================
# LOAD STYLE ENCODER
# ============================================================

def load_style_encoder():

    checkpoint = torch.load(
        STYLE_CHECKPOINT,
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

    for parameter in model.parameters():

        parameter.requires_grad_(False)

    return model


# ============================================================
# LOAD WIDTH PREDICTOR
# ============================================================

def load_width_predictor(vocabulary):

    checkpoint = torch.load(
        WIDTH_CHECKPOINT,
        map_location="cpu",
        weights_only=True
    )

    model = HandwritingWidthPredictor(
        vocab_size=len(vocabulary),
        embedding_dim=96,
        hidden_size=128,
        lstm_layers=2,
        dropout=0.2,
        style_dim=256
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE).eval()

    return model


# ============================================================
# LOAD GENERATOR V2
# ============================================================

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

    model = model.to(DEVICE).eval()

    print(
        "Generator checkpoint epoch:",
        checkpoint["epoch"]
    )

    return model


# ============================================================
# LOAD CRNN
# ============================================================

def load_crnn(vocabulary):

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

    model = model.to(DEVICE).eval()

    for parameter in model.parameters():

        parameter.requires_grad_(False)

    return model


# ============================================================
# SELECT UNSEEN WRITER REFERENCES
# ============================================================

def load_reference_episode(vocabulary):

    dataset, loader = create_episode_loader(

        csv_path=REFERENCE_CSV,

        vocabulary=vocabulary,

        num_references=5,

        batch_size=1,

        training=False,

        shuffle=False,

        mode="cross_form",

        seed=42

    )

    if len(dataset) == 0:

        raise RuntimeError(
            "No eligible reference writers found."
        )

    batch = next(iter(loader))

    # The actual target image in this batch is
    # deliberately not used.

    print("\nREFERENCE WRITER:", batch["writer_ids"][0])

    print(
        "Reference IDs:",
        batch["support_line_ids"][0]
    )

    print(
        "Reference forms:",
        batch["support_form_ids"][0]
    )

    print(
        "Five reference lines loaded."
    )

    return batch


# ============================================================
# EXTRACT STYLE EMBEDDING
# ============================================================

@torch.inference_mode()
def extract_style(style_model, batch):

    embedding = extract_reference_style(
        style_model,
        batch["support_images"],
        batch["support_widths"]
    )

    return embedding


# ============================================================
# PREDICT HANDWRITING WIDTH
# ============================================================

@torch.inference_mode()
def predict_handwriting_width(
    width_model,
    vocabulary,
    text,
    style_embedding,
    content_widths
):

    token_ids = vocabulary.encode(text)

    if not token_ids:

        raise ValueError(
            "Text produced an empty token sequence."
        )

    tokens = torch.tensor(
        token_ids,
        dtype=torch.long,
        device=DEVICE
    ).unsqueeze(0)

    lengths = torch.tensor(
        [len(token_ids)],
        dtype=torch.long
    )

    word_counts = torch.tensor(
        [len(text.split())],
        dtype=torch.float32,
        device=DEVICE
    )

    predicted_ratio = width_model(

        tokens=tokens,

        lengths=lengths,

        style_embedding=style_embedding,

        content_widths=content_widths,

        word_counts=word_counts

    )

    predicted_width = (
        width_model.predict_width(
            predicted_ratio,
            content_widths
        )
    )

    # Safety limits for the initial prototype.

    predicted_width = predicted_width.clamp(
        min=64,
        max=4096
    )

    return tokens, lengths, predicted_width


# ============================================================
# IMAGE SAVING
# ============================================================

def save_grayscale_image(tensor, path):

    image = tensor.detach().float().cpu().numpy()

    image = np.squeeze(image)

    image = np.clip(
        image * 255.0,
        0,
        255
    ).astype(np.uint8)

    Image.fromarray(
        image,
        mode="L"
    ).save(path)


# ============================================================
# CRNN RECOGNITION
# ============================================================

@torch.inference_mode()
def recognize_image(
    recognizer,
    image,
    width,
    vocabulary
):

    log_probs = recognizer(image)

    input_lengths = torch.tensor(
        [
            width // 4
        ],
        dtype=torch.long
    )

    predictions = greedy_decode(
        log_probs,
        input_lengths,
        vocabulary
    )

    return predictions[0]


# ============================================================
# SAVE REFERENCE PREVIEW
# ============================================================

def save_references(batch):

    reference_images = batch["support_images"][0]

    reference_widths = batch["support_widths"][0]

    for i in range(reference_images.shape[0]):

        width = int(
            reference_widths[i].item()
        )

        save_grayscale_image(
            reference_images[i, :, :, :width],
            OUTPUT_DIR / f"reference_{i + 1}.png"
        )


# ============================================================
# MAIN INFERENCE
# ============================================================

@torch.inference_mode()
def main():

    if not torch.cuda.is_available():

        raise RuntimeError("CUDA unavailable")

    if not CUSTOM_TEXT.strip():

        raise ValueError("CUSTOM_TEXT cannot be empty")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.cuda.reset_peak_memory_stats()

    torch.manual_seed(RANDOM_SEED)

    print("=" * 65)

    print("INKMORPH - CUSTOM TEXT GENERATION")

    print("=" * 65)

    print("GPU:", torch.cuda.get_device_name(0))

    # --------------------------------------------------------
    # LOAD VOCABULARY
    # --------------------------------------------------------

    vocabulary = CharacterVocabulary.load()

    # Validate all characters before loading models.

    token_ids = vocabulary.encode(CUSTOM_TEXT)

    if not token_ids:

        raise RuntimeError(
            "No valid text tokens found."
        )

    if len(token_ids) > 300:

        raise ValueError(
            "For this prototype, keep the input under 300 characters."
        )

    print("\nCUSTOM TEXT:")

    print(CUSTOM_TEXT)

    print("Characters:", len(CUSTOM_TEXT))

    print("Tokens:", len(token_ids))

    # --------------------------------------------------------
    # LOAD MODELS
    # --------------------------------------------------------

    print("\nLoading models...")

    style_model = load_style_encoder()

    width_model = load_width_predictor(
        vocabulary
    )

    generator = load_generator(
        vocabulary
    )

    recognizer = load_crnn(
        vocabulary
    )

    print("All models loaded.")

    # --------------------------------------------------------
    # LOAD UNSEEN WRITER REFERENCES
    # --------------------------------------------------------

    batch = load_reference_episode(
        vocabulary
    )

    save_references(batch)

    # --------------------------------------------------------
    # EXTRACT WRITER STYLE
    # --------------------------------------------------------

    style_embedding = extract_style(
        style_model,
        batch
    )

    print(
        "\nStyle embedding:",
        tuple(style_embedding.shape)
    )

    # --------------------------------------------------------
    # RENDER NEW TEXT
    # --------------------------------------------------------

    content_images, content_widths = render_content_batch(
        [CUSTOM_TEXT]
    )

    content_images = content_images.to(DEVICE)

    content_widths = content_widths.to(DEVICE)

    print(
        "\nNatural content width:",
        int(content_widths[0].item())
    )

    # --------------------------------------------------------
    # ESTIMATE HANDWRITING WIDTH
    # --------------------------------------------------------

    tokens, text_lengths, predicted_widths = (
        predict_handwriting_width(
            width_model,
            vocabulary,
            CUSTOM_TEXT,
            style_embedding,
            content_widths
        )
    )

    predicted_width = int(
        predicted_widths[0].item()
    )

    print(
        "Predicted handwriting width:",
        predicted_width
    )

    # --------------------------------------------------------
    # SAVE CONTENT GUIDE
    # --------------------------------------------------------

    content_width = int(
        content_widths[0].item()
    )

    save_grayscale_image(
        content_images[0, :, :, :content_width],
        OUTPUT_DIR / "printed_content_guide.png"
    )

    # --------------------------------------------------------
    # GENERATOR INPUTS
    # --------------------------------------------------------

    inputs = {

        "content_images": content_images,

        "content_widths": content_widths,

        "tokens": tokens,

        "text_lengths": text_lengths,

        "style_embedding": style_embedding,

        "target_widths": predicted_widths

    }

    # --------------------------------------------------------
    # DETERMINISTIC PRIOR GENERATION
    # --------------------------------------------------------

    print("\nGenerating prior mean...")

    prior_mean_result = generator.generate(
        **inputs,
        sample=False
    )

    prior_mean = prior_mean_result[
        "reconstruction"
    ]

    # --------------------------------------------------------
    # STOCHASTIC GENERATIONS
    # --------------------------------------------------------

    generated_images = [prior_mean]

    for index in range(NUM_GENERATIONS):

        torch.manual_seed(
            RANDOM_SEED + index + 1
        )

        result = generator.generate(
            **inputs,
            sample=True
        )

        generated_images.append(
            result["reconstruction"]
        )

    # --------------------------------------------------------
    # RECOGNITION + STYLE EVALUATION
    # --------------------------------------------------------

    report = {

        "text": CUSTOM_TEXT,

        "reference_writer": batch["writer_ids"][0],

        "reference_line_ids": batch["support_line_ids"][0],

        "natural_content_width": content_width,

        "predicted_handwriting_width": predicted_width,

        "generated_outputs": []

    }

    print("\n" + "=" * 65)

    print("GENERATION RESULTS")

    print("=" * 65)

    for index, image in enumerate(
        generated_images
    ):

        name = (
            "prior_mean"
            if index == 0
            else f"sample_{index}"
        )

        path = (
            OUTPUT_DIR
            / f"{name}.png"
        )

        save_grayscale_image(
            image[0, :, :, :predicted_width],
            path
        )

        # CRNN recognition.

        recognized_text = recognize_image(
            recognizer,
            image,
            predicted_width,
            vocabulary
        )

        # Style consistency.

        generated_style = extract_generated_style(
            style_model,
            image,
            predicted_widths
        )

        similarity = F.cosine_similarity(
            generated_style,
            style_embedding,
            dim=1
        ).item()

        print(f"\n{name.upper()}")

        print("Saved:", path)

        print("CRNN transcription:", recognized_text)

        print("Style cosine similarity:", f"{similarity:.5f}")

        report["generated_outputs"].append({

            "name": name,

            "file": path.name,

            "recognized_text": recognized_text,

            "style_cosine_similarity": similarity

        })

    # --------------------------------------------------------
    # SAVE REPORT
    # --------------------------------------------------------

    report_path = (
        OUTPUT_DIR / "generation_report.json"
    )

    with report_path.open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            report,
            f,
            indent=4
        )

    # --------------------------------------------------------
    # GPU REPORT
    # --------------------------------------------------------

    torch.cuda.synchronize()

    memory = (
        torch.cuda.max_memory_allocated()
        / 1024**3
    )

    print("\n" + "=" * 65)

    print("CUSTOM GENERATION COMPLETED")

    print("Writer:", batch["writer_ids"][0])

    print("Predicted width:", predicted_width)

    print("GPU memory:", f"{memory:.3f} GB")

    print("Output directory:", OUTPUT_DIR)

    print("=" * 65)


if __name__ == "__main__":

    main()
