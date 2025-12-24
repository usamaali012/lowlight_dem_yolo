"""
Step 7 – Train DEM + YOLO together on ExDark.

Assumes:
  - ExDark_yolo dataset prepared exactly as before
  - YOLO baseline already trained at runs/detect/train4/weights/best.pt
  - dem_module.py contains DEM, loss_exposure, loss_color
  - dataset_exdark.py contains ExDarkYOLODataset, yolo_collate_fn
"""

import os
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader

from ultralytics import YOLO
from ultralytics.utils import loss as yolo_loss  # for monkey patch

from dataset_exdark import ExDarkYOLODataset, yolo_collate_fn
from dem_module import DEM   # use your actual file / class names
from dem_losses import loss_exposure, loss_color


# ------------------------------------------------------------------
# 1) MONKEY-PATCH v8DetectionLoss SO hyp CAN BE A DICT OR NAMESPACE
# ------------------------------------------------------------------

_original_v8_init = yolo_loss.v8DetectionLoss.__init__


def _patched_v8_init(self, model, tal_topk: int = 10):
    """
    Wrap original __init__, then fix self.hyp so that code like
    `self.hyp.box` always works even if it's originally a dict.
    """
    _original_v8_init(self, model, tal_topk)

    h = self.hyp
    # If it's still a plain dict, convert to SimpleNamespace
    if isinstance(h, dict):
        h = SimpleNamespace(**h)

    # Make sure the core attributes exist (with sane defaults)
    defaults = dict(box=7.5, cls=0.5, dfl=1.5)
    for k, v in defaults.items():
        if not hasattr(h, k):
            setattr(h, k, v)

    self.hyp = h  # replace with cleaned namespace


# Actually patch the class used inside Ultralytics
yolo_loss.v8DetectionLoss.__init__ = _patched_v8_init


# ------------------------------------------------------------------
# 2) TRAINING LOOP: DEM + YOLO
# ------------------------------------------------------------------

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # --- Dataset & DataLoader (same ExDark_yolo layout as before) ---
    train_dataset = ExDarkYOLODataset(
        images_dir="data/ExDark_yolo/images/train",
        labels_dir="data/ExDark_yolo/labels/train",
        img_size=640,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=8,
        shuffle=True,
        num_workers=0 if os.name == "nt" else 4,
        pin_memory=True,
        collate_fn=yolo_collate_fn,
    )

    print("Train dataset size:", len(train_dataset))

    # --- Load YOLO baseline detector (frozen as backbone) ---
    BEST_WEIGHTS = Path("runs/detect/train4/weights/best.pt")
    assert BEST_WEIGHTS.exists(), f"Baseline weights not found at {BEST_WEIGHTS}"

    print(f"Loading YOLO weights from: {BEST_WEIGHTS}")
    yolo = YOLO(str(BEST_WEIGHTS))
    det_model = yolo.model.to(device)
    det_model.train()

    # In some versions args may still be a dict; make it a namespace too
    if isinstance(det_model.args, dict):
        det_model.args = SimpleNamespace(**det_model.args)
    # also give args.box/cls/dfl defaults if missing
    for k, v in dict(box=7.5, cls=0.5, dfl=1.5).items():
        if not hasattr(det_model.args, k):
            setattr(det_model.args, k, v)

    print(
        "det_model.args:",
        {k: getattr(det_model.args, k) for k in ("box", "cls", "dfl")}
    )

    # --- DEM module (only thing we train) ---
    dem = DEM().to(device)

    # freeze YOLO; DEM is the trainable part
    # for p in det_model.parameters():
        # p.requires_grad = False

    # optimizer = torch.optim.Adam(dem.parameters(), lr=1e-3)
    # epochs = 15  # you can increase later once it's stable
    
    # unfreeze detector for joint fine-tuning
    for p in det_model.parameters():
        p.requires_grad = True

    optimizer = torch.optim.Adam(
        [
            {"params": dem.parameters(), "lr": 1e-3},   # DEM: higher LR
            {"params": det_model.parameters(), "lr": 1e-4},  # YOLO: smaller LR
        ]
    )
    epochs = 8
    
    print(
        f"Total trainable params – DEM: "
        f"{sum(p.numel() for p in dem.parameters() if p.requires_grad):,}"
    )

    for epoch in range(epochs):
        det_model.train()
        dem.train()

        for i, (imgs, targets) in enumerate(train_loader):
            imgs = imgs.to(device).float() / 255.0  # [B,3,640,640]

            # YOLO target format: (img_idx, cls, xc, yc, w, h)
            batch_idx = targets[:, 0].long().to(device)
            cls = targets[:, 1].to(device)
            bboxes = targets[:, 2:6].to(device)

            # DEM forward
            enhanced = dem(imgs)  # same shape as imgs, in [0,1] (if your DEM works that way)

            # Build batch dict expected by det_model.loss()
            batch = {
                "img": enhanced,
                "batch_idx": batch_idx,
                "cls": cls,
                "bboxes": bboxes,
            }

            # --- Detection loss ---
            det_loss_vec, det_loss_items = det_model.loss(batch)
            # det_loss_vec is [box_loss, cls_loss, dfl_loss] * batch_size
            batch_size = imgs.shape[0]
            det_loss = det_loss_vec.sum() / batch_size

            # --- DEM regularization losses (same as Phase 1) ---
            exp_loss = loss_exposure(enhanced, target=0.6)
            col_loss = loss_color(enhanced)

            # total_loss = det_loss + 0.1 * exp_loss + 0.1 * col_loss
            total_loss = det_loss + 0.05 * exp_loss + 0.01 * col_loss

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            if i % 50 == 0:
                print(
                    f"Epoch {epoch+1}/{epochs} | "
                    f"Iter {i:04d} | "
                    f"det={det_loss.item():.4f} "
                    f"exp={exp_loss.item():.4f} "
                    f"col={col_loss.item():.4f} "
                    f"total={total_loss.item():.4f}"
                )

        # you can optionally save a checkpoint after each epoch
        out_dir = Path("runs/dem_yolo")
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "epoch": epoch + 1,
                "dem_state_dict": dem.state_dict(),
                "yolo_weights": str(BEST_WEIGHTS),  # reference only
            },
            out_dir / f"dem_epoch{epoch+1}.pt",
        )
        print(f"Saved DEM checkpoint to {out_dir / f'dem_epoch{epoch+1}.pt'}")


if __name__ == "__main__":
    main()
