
from pathlib import Path
import sys
import csv
import json

import numpy as np
import torch
import torch.nn.functional as F
import cv2

from PIL import Image, ImageDraw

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
    ROOT / "outputs/style_content_control"
)

# Experiment A: exactly the same text.

SAME_TEXT = (
    "Artificial intelligence is changing the world."
)

# Experiment B: exactly the same writer.

DIFFERENT_TEXTS = [

    "The future belongs to those who build it.",

    "Machine learning can transform everyday experiences.",

    "Never stop experimenting with new ideas."

]

NUM_WRITERS = 3

# Optional mild export sharpening.
# Original grayscale remains the primary output.

EXPORT_SHARPENING = True

SHARPEN_AMOUNT = 0.10
SHARPEN_SIGMA = 0.7


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    torch.manual_seed(seed)

    torch.cuda.manual_seed_all(seed)

    np.random.seed(seed)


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

        num_writers=len(
            checkpoint["writer_to_label"]
        ),

        embedding_dim=checkpoint["config"]["embedding_dim"]

    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE).eval()

    for p in model.parameters():
        p.requires_grad_(False)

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
# LOAD GENERATOR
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

    model = model.to(DEVICE).eval()

    for p in model.parameters():
        p.requires_grad_(False)

    return model


# ============================================================
# SELECT UNSEEN WRITERS
# ============================================================

def load_writer_episodes(vocabulary):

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

    if len(dataset) < NUM_WRITERS:

        raise RuntimeError(
            "Not enough eligible writers."
        )

    episodes = []

    for batch in loader:

        episodes.append(batch)

        if len(episodes) >= NUM_WRITERS:
            break

    writer_ids = [
        batch["writer_ids"][0]
        for batch in episodes
    ]

    if len(set(writer_ids)) != NUM_WRITERS:

        raise RuntimeError(
            "Selected writers are not distinct."
        )

    print("\nSELECTED WRITERS")

    for writer_id in writer_ids:
        print("Writer:", writer_id)

    return episodes


# ============================================================
# SAVE IMAGE
# ============================================================

def save_image(tensor, path):

    image = (
        tensor.detach()
        .float()
        .cpu()
        .numpy()
        .squeeze()
    )

    image = np.clip(
        image * 255,
        0,
        255
    ).astype(np.uint8)

    Image.fromarray(
        image,
        mode="L"
    ).save(path)


# ============================================================
# OPTIONAL MILD SHARPENING
# ============================================================

def save_sharpened_copy(
    image_path,
    output_path
):

    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_GRAYSCALE
    )

    blurred = cv2.GaussianBlur(
        image,
        (0, 0),
        sigmaX=SHARPEN_SIGMA,
        sigmaY=SHARPEN_SIGMA
    )

    sharpened = cv2.addWeighted(
        image,
        1.0 + SHARPEN_AMOUNT,
        blurred,
        -SHARPEN_AMOUNT,
        0
    )

    sharpened = np.clip(
        sharpened,
        0,
        255
    ).astype(np.uint8)

    cv2.imwrite(
        str(output_path),
        sharpened
    )


# ============================================================
# GENERATE ONE CUSTOM SENTENCE
# ============================================================

@torch.inference_mode()
def generate_custom_line(
    text,
    batch,
    style_model,
    width_model,
    generator,
    recognizer,
    vocabulary,
    output_name
):

    # --------------------------------------------------------
    # STYLE EXTRACTION
    # --------------------------------------------------------

    style_embedding = extract_reference_style(
        style_model,
        batch["support_images"],
        batch["support_widths"]
    )

    # --------------------------------------------------------
    # TEXT TOKENIZATION
    # --------------------------------------------------------

    token_ids = vocabulary.encode(text)

    if not token_ids:

        raise ValueError(
            f"Empty token sequence: {text}"
        )

    tokens = torch.tensor(
        token_ids,
        dtype=torch.long,
        device=DEVICE
    ).unsqueeze(0)

    text_lengths = torch.tensor(
        [len(token_ids)],
        dtype=torch.long
    )

    # --------------------------------------------------------
    # NATURAL CONTENT RENDERING
    # --------------------------------------------------------

    content_images, content_widths = render_content_batch(
        [text]
    )

    content_images = content_images.to(DEVICE)

    content_widths = content_widths.to(DEVICE)

    # --------------------------------------------------------
    # WIDTH PREDICTION
    # --------------------------------------------------------

    word_counts = torch.tensor(
        [len(text.split())],
        dtype=torch.float32,
        device=DEVICE
    )

    predicted_ratio = width_model(

        tokens=tokens,

        lengths=text_lengths,

        style_embedding=style_embedding,

        content_widths=content_widths,

        word_counts=word_counts

    )

    predicted_widths = width_model.predict_width(
        predicted_ratio,
        content_widths
    )

    predicted_widths = predicted_widths.clamp(
        min=64,
        max=4096
    )

    # --------------------------------------------------------
    # PRIOR GENERATION
    # --------------------------------------------------------

    inputs = {

        "content_images": content_images,

        "content_widths": content_widths,

        "tokens": tokens,

        "text_lengths": text_lengths,

        "style_embedding": style_embedding,

        "target_widths": predicted_widths

    }

    result = generator.generate(
        **inputs,
        sample=False
    )

    generated = result["reconstruction"]

    width = int(
        predicted_widths[0].item()
    )

    # --------------------------------------------------------
    # SAVE ORIGINAL OUTPUT
    # --------------------------------------------------------

    image_path = (
        OUTPUT_DIR / f"{output_name}.png"
    )

    save_image(
        generated[0, :, :, :width],
        image_path
    )

    # Optional sharpened copy.

    if EXPORT_SHARPENING:

        sharpened_path = (
            OUTPUT_DIR / f"{output_name}_sharp.png"
        )

        save_sharpened_copy(
            image_path,
            sharpened_path
        )

    # --------------------------------------------------------
    # OCR EVALUATION
    # --------------------------------------------------------

    log_probs = recognizer(generated)

    input_lengths = torch.tensor(
        [generated.shape[-1] // 4],
        dtype=torch.long
    )

    recognized = greedy_decode(
        log_probs,
        input_lengths,
        vocabulary
    )[0]

    # --------------------------------------------------------
    # STYLE SIMILARITY
    # --------------------------------------------------------

    generated_style = extract_generated_style(
        style_model,
        generated,
        predicted_widths
    )

    similarity = F.cosine_similarity(
        generated_style,
        style_embedding,
        dim=1
    ).item()

    # --------------------------------------------------------
    # REPORT
    # --------------------------------------------------------

    report = {

        "output": image_path.name,

        "requested_text": text,

        "recognized_text": recognized,

        "predicted_width": width,

        "style_similarity": similarity,

        "content_width": int(
            content_widths[0].item()
        )

    }

    print("\nGENERATED:", output_name)

    print("Requested:", text)

    print("OCR:", recognized)

    print("Predicted width:", width)

    print("Style similarity:", f"{similarity:.5f}")

    return report


# ============================================================
# SAVE REFERENCE IMAGES
# ============================================================

def save_writer_references(batch, writer_id):

    folder = (
        OUTPUT_DIR
        / f"writer_{writer_id}"
        / "references"
    )

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    images = batch["support_images"][0]

    widths = batch["support_widths"][0]

    for i in range(images.shape[0]):

        width = int(widths[i].item())

        save_image(
            images[i, :, :, :width],
            folder / f"reference_{i + 1}.png"
        )


# ============================================================
# CONTACT SHEET
# ============================================================

def make_contact_sheet(records):

    cell_width = 1100

    cell_height = 115

    label_width = 260

    margin = 15

    sheet = Image.new(
        "RGB",
        (
            margin * 2 + label_width + cell_width,
            margin * 2 + len(records) * cell_height
        ),
        "white"
    )

    draw = ImageDraw.Draw(sheet)

    for i, record in enumerate(records):

        image_path = (
            OUTPUT_DIR / record["output"]
        )

        image = Image.open(
            image_path
        ).convert("L")

        image.thumbnail(
            (cell_width - 20, 85),
            Image.Resampling.LANCZOS
        )

        y = margin + i * cell_height

        label = (
            f"Writer: {record['writer_id']}\n"
            f"Experiment: {record['experiment']}\n"
            f"{record['requested_text'][:65]}"
        )

        draw.text(
            (margin, y + 20),
            label,
            fill="black"
        )

        sheet.paste(
            image.convert("RGB"),
            (
                margin + label_width,
                y + 10
            )
        )

    path = (
        OUTPUT_DIR
        / "style_content_control_comparison.png"
    )

    sheet.save(path)

    print("\nCONTACT SHEET:", path)


# ============================================================
# MAIN
# ============================================================

def main():

    if not torch.cuda.is_available():

        raise RuntimeError("CUDA unavailable")

    set_seed(20261219)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 65)

    print("INKMORPH STYLE AND CONTENT CONTROL EXPERIMENT")

    print("=" * 65)

    print("GPU:", torch.cuda.get_device_name(0))

    # --------------------------------------------------------
    # LOAD ALL MODELS
    # --------------------------------------------------------

    vocabulary = CharacterVocabulary.load()

    style_model = load_style_encoder()

    width_model = load_width_predictor(
        vocabulary
    )

    generator = load_generator(
        vocabulary
    )

    recognizer = load_recognizer(
        vocabulary
    )

    # --------------------------------------------------------
    # LOAD THREE UNSEEN WRITERS
    # --------------------------------------------------------

    writer_batches = load_writer_episodes(
        vocabulary
    )

    records = []

    # --------------------------------------------------------
    # EXPERIMENT A:
    # SAME TEXT, THREE DIFFERENT WRITERS
    # --------------------------------------------------------

    print("\n" + "=" * 65)

    print("EXPERIMENT A: SAME TEXT, DIFFERENT WRITERS")

    print("=" * 65)

    print("Input:", SAME_TEXT)

    for index, batch in enumerate(writer_batches):

        writer_id = batch["writer_ids"][0]

        save_writer_references(
            batch,
            writer_id
        )

        output_name = (
            f"same_text_writer_{writer_id}"
        )

        result = generate_custom_line(

            text=SAME_TEXT,

            batch=batch,

            style_model=style_model,

            width_model=width_model,

            generator=generator,

            recognizer=recognizer,

            vocabulary=vocabulary,

            output_name=output_name

        )

        result["writer_id"] = writer_id

        result["experiment"] = "same_text_different_writers"

        records.append(result)

    # --------------------------------------------------------
    # EXPERIMENT B:
    # THREE DIFFERENT SENTENCES, SAME WRITER
    # --------------------------------------------------------

    print("\n" + "=" * 65)

    print("EXPERIMENT B: DIFFERENT TEXT, SAME WRITER")

    print("=" * 65)

    # Reuse the first writer's five reference lines.

    selected_batch = writer_batches[0]

    selected_writer = selected_batch["writer_ids"][0]

    print("Selected writer:", selected_writer)

    for index, text in enumerate(DIFFERENT_TEXTS):

        output_name = (
            f"different_text_{index + 1}_writer_{selected_writer}"
        )

        result = generate_custom_line(

            text=text,

            batch=selected_batch,

            style_model=style_model,

            width_model=width_model,

            generator=generator,

            recognizer=recognizer,

            vocabulary=vocabulary,

            output_name=output_name

        )

        result["writer_id"] = selected_writer

        result["experiment"] = "different_text_same_writer"

        records.append(result)

    # --------------------------------------------------------
    # SAVE REPORTS
    # --------------------------------------------------------

    report_path = (
        OUTPUT_DIR / "style_content_control_report.json"
    )

    with report_path.open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            records,
            f,
            indent=4
        )

    csv_path = (
        OUTPUT_DIR / "style_content_control_report.csv"
    )

    with csv_path.open(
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

    # --------------------------------------------------------
    # CONTACT SHEET
    # --------------------------------------------------------

    make_contact_sheet(
        records
    )

    # --------------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 65)

    print("STYLE AND CONTENT CONTROL COMPLETED")

    print("Generated lines:", len(records))

    print("Different writers:", len(writer_batches))

    print("Different sentences:", len(DIFFERENT_TEXTS))

    print("Reports:", OUTPUT_DIR)

    print("=" * 65)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
