import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
import torchvision.transforms.functional as F
from ultralytics import YOLO

from dem_module import DEM  # your DEM implementation


# ---------- CONFIG ----------
VAL_IMAGES_DIR = Path("data/ExDark_yolo/images/val")
BEST_WEIGHTS = Path("runs/detect/train4/weights/best.pt")
DEM_CKPT = Path("runs/dem_yolo/dem_epoch15.pt")  # your best DEM
OUT_DIR = Path("runs/dem_yolo/vis_exdark")
OUT_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = 640
NUM_EXAMPLES = 10          # how many images to visualize
CONF_VIS = 0.25            # confidence threshold for drawing boxes


def load_models(device):
    assert BEST_WEIGHTS.exists(), f"YOLO weights not found at {BEST_WEIGHTS}"
    yolo = YOLO(str(BEST_WEIGHTS))

    assert DEM_CKPT.exists(), f"DEM checkpoint not found at {DEM_CKPT}"
    ckpt = torch.load(DEM_CKPT, map_location=device)
    dem_state = ckpt.get("dem_state_dict", ckpt.get("dem_state"))
    dem = DEM().to(device)
    dem.load_state_dict(dem_state)
    dem.eval()

    return yolo, dem


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    yolo, dem = load_models(device)

    # Collect some val images
    image_paths = sorted(
        [p for p in VAL_IMAGES_DIR.rglob("*")
         if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]]
    )
    if len(image_paths) == 0:
        raise RuntimeError(f"No images found under {VAL_IMAGES_DIR}")

    selected = image_paths[:NUM_EXAMPLES]
    print(f"Visualizing {len(selected)} images from ExDark val...")

    for img_path in selected:
        img = Image.open(img_path).convert("RGB")

        # ---------------- Baseline YOLO on original ----------------
        img_np = np.ascontiguousarray(np.array(img))  # H,W,3 RGB
        results_base = yolo.predict(
            source=img_np,
            imgsz=IMG_SIZE,
            conf=CONF_VIS,
            device=device,
            verbose=False,
        )
        base_annot = results_base[0].plot()  # BGR
        base_annot = base_annot[:, :, ::-1]  # BGR -> RGB

        # ---------------- DEM + YOLO ----------------
        img_t = F.to_tensor(img).unsqueeze(0).to(device)  # [1,3,H,W] in [0,1]

        with torch.no_grad():
            enhanced = dem(img_t).clamp(0.0, 1.0)

        enh_np = enhanced[0].cpu().permute(1, 2, 0).numpy()
        enh_np = np.clip(enh_np * 255.0, 0, 255).astype(np.uint8)
        enh_np = np.ascontiguousarray(enh_np)

        results_dem = yolo.predict(
            source=enh_np,
            imgsz=IMG_SIZE,
            conf=CONF_VIS,
            device=device,
            verbose=False,
        )
        dem_annot = results_dem[0].plot()  # BGR
        dem_annot = dem_annot[:, :, ::-1]  # to RGB

        # Make sure shapes match
        h = min(base_annot.shape[0], dem_annot.shape[0])
        w = min(base_annot.shape[1], dem_annot.shape[1])
        base_annot = base_annot[:h, :w, :]
        dem_annot = dem_annot[:h, :w, :]

        combined = np.concatenate([base_annot, dem_annot], axis=1)

        out_path = OUT_DIR / f"{img_path.stem}_baseline_vs_dem.jpg"
        Image.fromarray(combined).save(out_path)

        print("Saved:", out_path)

    print("\nDone. Pick a few of these .jpg files for your report figures:")
    print(" ", OUT_DIR)


if __name__ == "__main__":
    main()
