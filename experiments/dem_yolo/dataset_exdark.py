# experiments/dem_yolo/dataset_exdark.py

from pathlib import Path
from typing import List, Tuple

import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms.functional as F


class ExDarkYOLODataset(Dataset):
    """
    Dataset for ExDark_yolo in standard YOLO format.

    Expects:
        images_dir = data/ExDark_yolo/images/<split>
        labels_dir = data/ExDark_yolo/labels/<split>

    Each label file is YOLO format:
        <class> <x_center> <y_center> <width> <height>  (all normalized)
    """

    def __init__(self,
                 images_dir: str,
                 labels_dir: str,
                 img_size: int = 640):
        super().__init__()

        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self.img_size = img_size

        exts = (".jpg", ".jpeg", ".png", ".bmp")
        self.image_paths: List[Path] = sorted(
            [p for p in self.images_dir.rglob("*") if p.suffix.lower() in exts]
        )

        if len(self.image_paths) == 0:
            raise RuntimeError(f"No images found in {self.images_dir}")

        # For each image, build the corresponding label path
        self.label_paths: List[Path] = []
        for img_path in self.image_paths:
            rel = img_path.relative_to(self.images_dir)
            label_path = self.labels_dir / rel
            label_path = label_path.with_suffix(".txt")
            self.label_paths.append(label_path)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path = self.image_paths[idx]
        label_path = self.label_paths[idx]

        # --- Load image ---
        img = Image.open(img_path).convert("RGB")
        img = F.resize(img, [self.img_size, self.img_size])
        img_tensor = F.to_tensor(img)  # [3, H, W] in [0, 1]

        # --- Load labels ---
        if label_path.is_file():
            with label_path.open("r") as f:
                lines = [l.strip() for l in f.readlines() if l.strip()]
        else:
            lines = []

        targets = []
        for line in lines:
            parts = line.split()
            if len(parts) != 5:
                continue
            cls = int(float(parts[0]))
            x_c = float(parts[1])
            y_c = float(parts[2])
            w = float(parts[3])
            h = float(parts[4])
            targets.append([cls, x_c, y_c, w, h])

        if len(targets) > 0:
            targets_tensor = torch.tensor(targets, dtype=torch.float32)  # [N, 5]
        else:
            targets_tensor = torch.zeros((0, 5), dtype=torch.float32)    # [0, 5]

        return img_tensor, targets_tensor


def yolo_collate_fn(batch):
    """
    Custom collate function:

    - Stacks images into [B, 3, H, W]
    - Concatenates all targets into [M, 6] as:
        [batch_index, class, x_c, y_c, w, h]
    """
    imgs = [b[0] for b in batch]
    targets_list = [b[1] for b in batch]

    imgs = torch.stack(imgs, dim=0)

    all_targets = []
    for batch_idx, t in enumerate(targets_list):
        if t.numel() == 0:
            continue
        # t: [N, 5] -> add batch index column
        b_idx = torch.full((t.size(0), 1), batch_idx, dtype=t.dtype)
        all_targets.append(torch.cat([b_idx, t], dim=1))  # [N, 6]

    if len(all_targets) > 0:
        targets = torch.cat(all_targets, dim=0)  # [M, 6]
    else:
        targets = torch.zeros((0, 6), dtype=torch.float32)

    return imgs, targets
