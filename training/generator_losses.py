
import torch
import torch.nn.functional as F


# ==================================================
# 1. WEIGHTED RECONSTRUCTION LOSS
# ==================================================

def reconstruction_loss(
    generated,
    target,
    target_widths,
    ink_weight=4.0
):

    B, C, H, W = target.shape

    positions = torch.arange(
        W,
        device=target.device
    )

    mask = (
        positions.unsqueeze(0)
        < target_widths.unsqueeze(1)
    )

    mask = mask[:, None, None, :].expand_as(target)

    # Give dark handwriting pixels more importance.

    weights = (
        1.0 + ink_weight * (1.0 - target)
    )

    difference = (
        generated - target
    ).abs()

    loss = (
        difference * weights * mask
    ).sum() / (
        weights * mask
    ).sum().clamp(min=1.0)

    return loss


# ==================================================
# 2. CTC RECOGNITION LOSS
# ==================================================


def recognition_loss(
    recognizer,
    generated,
    tokens,
    text_lengths,
    target_widths,
    blank_index=0
):

    """
    Frozen CRNN with gradients propagated to generated images.

    Disables cuDNN for this forward pass so that the
    LSTM can support backward propagation in eval mode.

    CRNN parameters remain frozen.
    """

    # Keep recognizer in evaluation mode.
    recognizer.eval()

    # Important:
    # Native PyTorch RNN implementation supports backward
    # through inputs even when the RNN is in eval mode.

    with torch.backends.cudnn.flags(enabled=False):

        log_probs = recognizer(generated)

    # Concatenate valid target sequences.

    targets = torch.cat([
        tokens[i, :length]
        for i, length in enumerate(
            text_lengths.tolist()
        )
    ])

    targets = targets.to(
        generated.device,
        dtype=torch.long
    )

    # CRNN horizontal reduction = 4x.

    input_lengths = torch.div(
        target_widths.detach().cpu(),
        4,
        rounding_mode="floor"
    )

    target_lengths = text_lengths.detach().cpu()

    criterion = torch.nn.CTCLoss(
        blank=blank_index,
        reduction="mean",
        zero_infinity=False
    )

    loss = criterion(
        log_probs.float(),
        targets,
        input_lengths,
        target_lengths
    )

    if not torch.isfinite(loss):

        raise RuntimeError(
            "Non-finite CTC recognition loss"
        )

    return loss



# ==================================================
# 3. REFERENCE STYLE EMBEDDING
# ==================================================

@torch.no_grad()
def extract_reference_style(
    style_encoder,
    support_images,
    support_widths
):

    B, K, C, H, W = support_images.shape

    images = support_images.reshape(
        B * K,
        C,
        H,
        W
    ).to(
        next(style_encoder.parameters()).device
    )

    widths = support_widths.reshape(
        -1
    ).to(images.device)

    embeddings = style_encoder.encode(
        images,
        widths
    )

    embeddings = embeddings.reshape(
        B,
        K,
        -1
    )

    # Mean aggregation across the five
    # reference handwriting lines.

    style = embeddings.mean(
        dim=1
    )

    return F.normalize(
        style,
        p=2,
        dim=1
    )


# ==================================================
# 4. GENERATED IMAGE STYLE EMBEDDING
# ==================================================

def extract_generated_style(
    style_encoder,
    generated,
    target_widths,
    crop_width=512
):

    """
    Important:
    This function must NOT be decorated with no_grad.

    Gradients need to pass through the frozen encoder
    into the generated image.
    """

    device = generated.device

    crops = []

    valid_widths = []

    for i in range(generated.shape[0]):

        width = int(
            target_widths[i].item()
        )

        image = generated[
            i:i+1,
            :,
            :,
            :width
        ]

        if width > crop_width:

            left = (
                width - crop_width
            ) // 2

            image = image[
                ...,
                left:left + crop_width
            ]

            valid_width = crop_width

        else:

            padding = crop_width - width

            image = F.pad(
                image,
                (0, padding, 0, 0),
                value=1.0
            )

            valid_width = width

        crops.append(image)

        valid_widths.append(valid_width)

    crops = torch.cat(
        crops,
        dim=0
    )

    widths = torch.tensor(
        valid_widths,
        device=device,
        dtype=torch.long
    )

    embeddings = style_encoder.encode(
        crops,
        widths
    )

    return embeddings


# ==================================================
# 5. STYLE CONSISTENCY LOSS
# ==================================================

def style_consistency_loss(
    generated_style,
    reference_style
):

    similarities = F.cosine_similarity(
        generated_style,
        reference_style.detach(),
        dim=1
    )

    return (
        1.0 - similarities
    ).mean()


# ==================================================
# 6. SOBEL EDGE LOSS
# ==================================================

def edge_loss(
    generated,
    target,
    target_widths
):

    device = generated.device

    sobel_x = torch.tensor(
        [
            [-1., 0., 1.],
            [-2., 0., 2.],
            [-1., 0., 1.]
        ],
        device=device
    ).view(1, 1, 3, 3) / 8.0

    sobel_y = torch.tensor(
        [
            [-1., -2., -1.],
            [0., 0., 0.],
            [1., 2., 1.]
        ],
        device=device
    ).view(1, 1, 3, 3) / 8.0

    def gradients(image):

        gx = F.conv2d(
            image,
            sobel_x,
            padding=1
        )

        gy = F.conv2d(
            image,
            sobel_y,
            padding=1
        )

        return gx, gy

    generated_x, generated_y = gradients(generated)

    target_x, target_y = gradients(target)

    B, C, H, W = target.shape

    positions = torch.arange(
        W,
        device=device
    )

    mask = (
        positions.unsqueeze(0)
        < target_widths.unsqueeze(1)
    )

    mask = mask[:, None, None, :].expand_as(target)

    difference = (
        (generated_x - target_x).abs()
        +
        (generated_y - target_y).abs()
    )

    loss = (
        difference * mask
    ).sum() / (
        2.0 * mask.sum().clamp(min=1)
    )

    return loss


# ==================================================
# 7. COMBINED LOSS
# ==================================================

def combined_generator_loss(
    generated,
    target,
    target_widths,
    ctc_loss,
    style_loss,
    edge_loss_value,
    kl_loss,
    weights
):

    reconstruction = reconstruction_loss(
        generated,
        target,
        target_widths
    )

    total = (

        weights["reconstruction"] * reconstruction

        + weights["ctc"] * ctc_loss

        + weights["style"] * style_loss

        + weights["edge"] * edge_loss_value

        + weights["kl"] * kl_loss

    )

    return total, {

        "reconstruction": reconstruction,

        "ctc": ctc_loss,

        "style": style_loss,

        "edge": edge_loss_value,

        "kl": kl_loss,

        "total": total

    }
