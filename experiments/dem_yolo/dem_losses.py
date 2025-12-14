# experiments/dem_yolo/dem_losses.py

import torch
import torch.nn as nn


def loss_exposure(
    img: torch.Tensor,
    patch_size: int = 16,
    target: float = 0.6
) -> torch.Tensor:
    """
    Exposure loss (Zero-DCE style):

    - img: [B, 3, H, W] in [0, 1]
    - Convert to grayscale
    - Average over non-overlapping patches
    - Encourage each patch mean to be close to `target`
    """
    if img.dim() != 4 or img.size(1) != 3:
        raise ValueError("loss_exposure expects img with shape [B, 3, H, W]")

    # Convert to grayscale (simple channel mean)
    gray = img.mean(dim=1, keepdim=True)  # [B, 1, H, W]

    # Average over patches to get local exposure
    pool = nn.AvgPool2d(patch_size)
    avg = pool(gray)  # [B, 1, H//ps, W//ps]

    target_tensor = torch.full_like(avg, float(target))
    loss = torch.mean((avg - target_tensor) ** 2)
    return loss


def loss_color(img: torch.Tensor) -> torch.Tensor:
    """
    Color constancy loss:

    - img: [B, 3, H, W] in [0, 1]
    - Encourages global means of R, G, B channels to be similar
    """
    if img.dim() != 4 or img.size(1) != 3:
        raise ValueError("loss_color expects img with shape [B, 3, H, W]")

    # Global means per channel
    r_mean = img[:, 0, :, :].mean()
    g_mean = img[:, 1, :, :].mean()
    b_mean = img[:, 2, :, :].mean()

    loss = (
        (r_mean - g_mean) ** 2 +
        (g_mean - b_mean) ** 2 +
        (b_mean - r_mean) ** 2
    )
    return loss


if __name__ == "__main__":
    # Quick self-test
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Fake batch of slightly dark, slightly tinted images
    x = torch.rand(4, 3, 256, 256, device=device) * 0.4  # in [0, 0.4]

    le = loss_exposure(x, patch_size=16, target=0.6)
    lc = loss_color(x)

    print("loss_exposure:", float(le))
    print("loss_color   :", float(lc))
