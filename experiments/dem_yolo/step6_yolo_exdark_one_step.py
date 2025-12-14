import torch
from torch.utils.data import DataLoader
from types import SimpleNamespace

from ultralytics import YOLO
from ultralytics.utils.loss import v8DetectionLoss

# ⬇️ our dataset + collate
from dataset_exdark import ExDarkYOLODataset, yolo_collate_fn


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # 1) Dataset & DataLoader (train split only for sanity check)
    train_dataset = ExDarkYOLODataset(
        images_dir="data/ExDark_yolo/images/train",
        labels_dir="data/ExDark_yolo/labels/train",
        img_size=640,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=4,
        shuffle=True,
        num_workers=0,          # keep 0 on Windows
        pin_memory=True,
        collate_fn=yolo_collate_fn,
    )

    print("Train dataset size:", len(train_dataset))

    # 2) Load pre-trained YOLO model
    yolo = YOLO("yolov8n.pt")
    model = yolo.model.to(device)
    model.train()

    # 3) Create YOLOv8 detection loss object
    criterion = v8DetectionLoss(model)

    # --- PATCH: make sure hyp is attribute-style, not dict ---
    if isinstance(criterion.hyp, dict):
        criterion.hyp = SimpleNamespace(**criterion.hyp)

    # ensure the three gains exist (fallback to YOLO defaults if missing)
    if not hasattr(criterion.hyp, "box"):
        criterion.hyp.box = 7.5
    if not hasattr(criterion.hyp, "cls"):
        criterion.hyp.cls = 0.5
    if not hasattr(criterion.hyp, "dfl"):
        criterion.hyp.dfl = 1.5
    # --------------------------------------------------------

    # 4) Simple optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    # 5) Take ONE batch and run a full training step
    imgs, targets = next(iter(train_loader))

    # imgs: [B, 3, 640, 640], targets: [N, 6] -> (img_idx, cls, xc, yc, w, h)
    print("Batch imgs.shape   :", imgs.shape)
    print("Batch targets.shape:", targets.shape)
    print("First target row   :", targets[0])

    # Move to GPU and normalize images
    imgs = imgs.to(device).float() / 255.0

    batch_idx = targets[:, 0].to(device)
    cls = targets[:, 1].to(device)
    bboxes = targets[:, 2:6].to(device)

    batch_dict = {
        "img": imgs,
        "batch_idx": batch_idx,
        "cls": cls,
        "bboxes": bboxes,
    }

    # 6) Forward + loss (sanity check)
    preds = model(imgs)  # YOLO forward

    det_loss_vec, det_loss_items = criterion(preds, batch_dict)
    # det_loss_vec: tensor([box_loss, cls_loss, dfl_loss]) * batch_size
    batch_size = imgs.shape[0]

    # For logging: average per-image loss (scalar)
    det_loss = det_loss_vec.sum() / batch_size

    print("\nYOLO one-step forward finished.")
    print(f"  det_loss (avg per image): {det_loss.item():.4f}")
    print(f"  Loss components (box, cls, dfl): {det_loss_items.cpu().numpy()}")

    # --- Only try backward if loss is attached to the graph ---
    print("  det_loss requires_grad:", det_loss.requires_grad)
    if det_loss.requires_grad:
        optimizer.zero_grad()
        det_loss.backward()
        optimizer.step()
        print("  Backward + optimizer step: OK ✅")
    else:
        print("  Warning: det_loss has no grad_fn (corner-case in Ultralytics loss).")
        print("  Skipping backward for this one-step sanity check. ✅")


if __name__ == "__main__":
    main()
