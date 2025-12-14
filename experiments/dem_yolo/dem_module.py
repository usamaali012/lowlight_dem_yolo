# experiments/dem_yolo/dem_module.py

import torch
import torch.nn as nn


class DEM(nn.Module):
    """
    Differentiable Exposure Module (DEM)

    A tiny, Zero-DCE-style exposure adjuster:
    y_{t+1} = y_t + alpha * y_t * (1 - y_t)

    - x is expected in [0, 1]
    - alpha is learnable (per RGB channel)
    """

    def __init__(self, num_iters: int = 8, init_alpha: float = 0.1):
        super().__init__()
        self.num_iters = num_iters

        # One learnable alpha per channel: shape [1, 3, 1, 1]
        # Initialized to a small positive value to gently brighten
        self.alpha = nn.Parameter(
            torch.full((1, 3, 1, 1), init_alpha, dtype=torch.float32)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, 3, H, W] in [0, 1]
        returns: enhanced image in [0, 1]
        """
        # Ensure float and roughly in [0,1]
        y = x.clamp(0.0, 1.0)

        for _ in range(self.num_iters):
            y = y + self.alpha * y * (1.0 - y)

        # Clamp final output to valid range
        y = torch.clamp(y, 0.0, 1.0)
        return y


if __name__ == "__main__":
    # Quick self-test when running this file directly
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dem = DEM(num_iters=8, init_alpha=0.1).to(device)

    # Fake dark image batch: values ~ 0.1
    x = torch.rand(2, 3, 256, 256, device=device) * 0.2

    with torch.no_grad():
        y = dem(x)

    print("Input range : ", float(x.min()), "→", float(x.max()))
    print("Output range: ", float(y.min()), "→", float(y.max()))
    print("alpha params:", dem.alpha.data.view(-1).tolist())
