# experiments/dem_yolo/test_dem_train_step.py

import torch
import torch.nn as nn

from dem_module import DEM
from dem_losses import loss_exposure, loss_color


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    # 1. Create DEM
    dem = DEM(num_iters=8, init_alpha=0.1).to(device)
    print("Initial alpha:", dem.alpha.data.view(-1).tolist())

    # 2. Dummy optimizer (for DEM only, for now)
    optimizer = torch.optim.Adam(dem.parameters(), lr=1e-3)

    # 3. Run a few fake training steps
    for step in range(5):
        # Fake dark-ish batch: values in [0, 0.2]
        imgs = torch.rand(4, 3, 256, 256, device=device) * 0.2

        # Forward through DEM
        enhanced = dem(imgs)

        # Dummy "detection" loss: pretend YOLO did something
        dummy_det_loss = enhanced.mean()  # just to test gradients

        # DEM-specific losses
        l_exp = loss_exposure(enhanced, patch_size=16, target=0.6)
        l_col = loss_color(enhanced)

        lambda_exp = 0.1
        lambda_col = 0.01

        total_loss = dummy_det_loss + lambda_exp * l_exp + lambda_col * l_col

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        print(
            f"Step {step} | "
            f"det={float(dummy_det_loss):.4f} "
            f"exp={float(l_exp):.4f} "
            f"col={float(l_col):.4f} "
            f"total={float(total_loss):.4f}"
        )

    print("Updated alpha:", dem.alpha.data.view(-1).tolist())


if __name__ == "__main__":
    main()
