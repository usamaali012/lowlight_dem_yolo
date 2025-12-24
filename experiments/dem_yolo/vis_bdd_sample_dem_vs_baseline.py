import numpy as np
import torch
from pathlib import Path
from PIL import Image
import torchvision.transforms.functional as F
from ultralytics import YOLO

from dem_module import DEM  # your DEM class


# ---------- CONFIG ----------
BDD_IMG_DIR = Path("data/bdd_sample/val/img")   # <-- adjust this path if needed
OUT_DIR = Path("runs/dem_yolo/vis_bdd_sample")
OUT_DIR.mkdir(parents=True, exist_ok=True)

BEST_WEIGHTS = Path("runs/detect/train4/weights/best.pt")   # baseline YOLO
DEM_CKPT = Path("runs/dem_yolo/dem_epoch5.pt")              # your best DEM from C2
IMG_SIZE = 640
CONF_VIS = 0.25
MAX_IMAGES = 20   # we don't need more for qualitative tests


def load_models(device):
    assert BEST_WEIGHTS.exists(), f"YOLO weights not found at {BEST_WEIGHTS}"
    yolo = YOLO(str(BEST_WEIGHTS))

    assert DEM_CKPT.exists(), f"DEM checkpoint not found at {DEM_CKPT}"
    ckpt = torch.load(DEM_CKPT, map_location=device, weights_only=False)
    dem_state = ckpt.get("dem_state_dict", ckpt.get("dem_state"))
    dem = DEM().to(device)
    dem.load_state_dict(dem_state)
    dem.eval()

    return yolo, dem


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    yolo, dem = load_models(device)

    image_paths = sorted(
        p for p in BDD_IMG_DIR.iterdir()
        if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]
    )
    if not image_paths:
        raise RuntimeError(f"No images found in {BDD_IMG_DIR}")

    image_paths = image_paths[:MAX_IMAGES]
    print(f"Visualising {len(image_paths)} BDD sample images...")

    for img_path in image_paths:
        img = Image.open(img_path).convert("RGB")

        # Baseline YOLO on original
        img_np = np.array(img)
        img_np = np.ascontiguousarray(img_np)
        res_base = yolo.predict(
            source=img_np,
            imgsz=IMG_SIZE,
            conf=CONF_VIS,
            device=device,
            verbose=False,
        )
        base_annot = res_base[0].plot()[:, :, ::-1]  # BGR -> RGB

        # DEM + YOLO
        img_t = F.to_tensor(img).unsqueeze(0).to(device)  # [1,3,H,W] in [0,1]
        with torch.no_grad():
            enh = dem(img_t).clamp(0.0, 1.0)

        enh_np = enh[0].cpu().permute(1, 2, 0).numpy()
        enh_np = np.clip(enh_np * 255.0, 0, 255).astype(np.uint8)
        enh_np = np.ascontiguousarray(enh_np) 

        res_dem = yolo.predict(
            source=enh_np,
            imgsz=IMG_SIZE,
            conf=CONF_VIS,
            device=device,
            verbose=False,
        )
        dem_annot = res_dem[0].plot()[:, :, ::-1]  # BGR -> RGB

        # Align and stitch horizontally
        h = min(base_annot.shape[0], dem_annot.shape[0])
        w = min(base_annot.shape[1], dem_annot.shape[1])
        base_annot = base_annot[:h, :w, :]
        dem_annot = dem_annot[:h, :w, :]
        combined = np.concatenate([base_annot, dem_annot], axis=1)

        out_path = OUT_DIR / f"{img_path.stem}_baseline_vs_dem.jpg"
        Image.fromarray(combined).save(out_path)
        print("Saved:", out_path)

    print(f"\nDone. Check images in: {OUT_DIR}")


if __name__ == "__main__":
    main()
