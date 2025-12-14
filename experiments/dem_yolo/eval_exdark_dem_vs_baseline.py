import os
from pathlib import Path
from copy import deepcopy

import numpy as np
import torch
from PIL import Image
import torchvision.transforms.functional as F
from ultralytics import YOLO

from dem_module import DEM  # your DEM class


# -------------------------------------------------------------------
# CONFIG
# -------------------------------------------------------------------

# Toggle this to switch between baseline YOLO and DEM+YOLO
USE_DEM = True  # set False for baseline, True for DEM+YOLO

# Paths
BEST_WEIGHTS = Path("runs/detect/train4/weights/best.pt")    # baseline YOLO
DEM_CKPT = Path("runs/dem_yolo/dem_epoch15.pt")              # your best DEM epoch
VAL_IMAGES_DIR = Path("data/ExDark_yolo/images/val")
VAL_LABELS_DIR = Path("data/ExDark_yolo/labels/val")

IMG_SIZE = 640
NUM_CLASSES = 12
CLASS_NAMES = [
    "Bicycle", "Boat", "Bottle", "Bus", "Car", "Cat",
    "Chair", "Cup", "Dog", "Motorbike", "People", "Table",
]

CONF_THRES = 0.001  # low threshold so AP is not truncated
IOU_THRES = 0.5     # mAP50


# -------------------------------------------------------------------
# UTILS
# -------------------------------------------------------------------

def xywhn_to_xyxy(box):
    """Convert normalized [xc, yc, w, h] to [x1, y1, x2, y2] (normalized)."""
    xc, yc, w, h = box
    x1 = xc - w / 2.0
    y1 = yc - h / 2.0
    x2 = xc + w / 2.0
    y2 = yc + h / 2.0
    return np.array([x1, y1, x2, y2], dtype=np.float32)


def iou_xyxy(box1, box2):
    """IoU between two [x1,y1,x2,y2] (normalized)."""
    x11, y11, x12, y12 = box1
    x21, y21, x22, y22 = box2

    ix1 = max(x11, x21)
    iy1 = max(y11, y21)
    ix2 = min(x12, x22)
    iy2 = min(y12, y22)

    iw = max(ix2 - ix1, 0.0)
    ih = max(iy2 - iy1, 0.0)
    inter = iw * ih

    area1 = max(x12 - x11, 0.0) * max(y12 - y11, 0.0)
    area2 = max(x22 - x21, 0.0) * max(y22 - y21, 0.0)
    union = area1 + area2 - inter + 1e-16

    return inter / union


def compute_ap(rec, prec):
    """Compute AP as area under PR curve (trapezoidal rule)."""
    # append sentinel points
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))

    # make precision monotonically decreasing
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])

    # indices where recall changes
    idxs = np.where(mrec[1:] != mrec[:-1])[0]
    ap = np.sum((mrec[idxs + 1] - mrec[idxs]) * mpre[idxs + 1])
    return ap


# -------------------------------------------------------------------
# 1) Load GT boxes for val set
# -------------------------------------------------------------------

def load_ground_truth():
    """
    Returns:
      image_ids: list[str] of image file names (e.g. "2015_00001.jpg")
      gts_by_class: dict[c][image_id] -> list of dicts {bbox: np.array([xc,yc,w,h]), used: bool}
    """
    image_paths = sorted(
        [p for p in VAL_IMAGES_DIR.rglob("*") if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]]
    )
    image_ids = [p.name for p in image_paths]

    gts_by_class = {c: {} for c in range(NUM_CLASSES)}

    for img_path in image_paths:
        img_id = img_path.name
        rel = img_path.relative_to(VAL_IMAGES_DIR)
        label_path = VAL_LABELS_DIR / rel
        label_path = label_path.with_suffix(".txt")

        if not label_path.is_file():
            continue

        with label_path.open("r") as f:
            lines = [l.strip() for l in f.readlines() if l.strip()]

        for line in lines:
            parts = line.split()
            if len(parts) != 5:
                continue
            cls = int(float(parts[0]))
            xc = float(parts[1])
            yc = float(parts[2])
            w = float(parts[3])
            h = float(parts[4])

            if cls < 0 or cls >= NUM_CLASSES:
                continue

            gts_by_class[cls].setdefault(img_id, []).append(
                {"bbox": np.array([xc, yc, w, h], dtype=np.float32), "used": False}
            )

    return image_paths, image_ids, gts_by_class


# -------------------------------------------------------------------
# 2) Run model (baseline or DEM+YOLO) to get predictions
# -------------------------------------------------------------------

def collect_predictions(image_paths, image_ids, use_dem=True):
    """
    Returns:
      preds_by_class: dict[c] -> list of (image_id, score, bbox_xywh_normalized)
    """
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    # Load YOLO model (same weights for baseline and DEM runs)
    assert BEST_WEIGHTS.exists(), f"Best weights not found at {BEST_WEIGHTS}"
    yolo = YOLO(str(BEST_WEIGHTS))

    # DEM (optional)
    if use_dem:
        assert DEM_CKPT.exists(), f"DEM checkpoint not found at {DEM_CKPT}"
        ckpt = torch.load(DEM_CKPT, map_location=device, weights_only=False)
        dem_state = ckpt["dem_state_dict"] if "dem_state_dict" in ckpt else ckpt["dem_state"]
        dem = DEM().to(device)
        dem.load_state_dict(dem_state)
        dem.eval()
    else:
        dem = None

    preds_by_class = {c: [] for c in range(NUM_CLASSES)}

    for img_path, img_id in zip(image_paths, image_ids):
        # --- Load image as tensor on device ---
        img = Image.open(img_path).convert("RGB")
        img_t = F.to_tensor(img).unsqueeze(0).to(device)  # [1,3,H,W] in [0,1]

        if dem is not None:
            with torch.no_grad():
                enhanced = dem(img_t).clamp(0.0, 1.0)
            input_img = enhanced[0].detach().cpu().numpy()
        else:
            input_img = img_t[0].detach().cpu().numpy()  # original

        # C,H,W -> H,W,C, uint8
        input_img = np.transpose(input_img, (1, 2, 0))
        input_img = np.clip(input_img * 255.0, 0, 255).astype(np.uint8)

        # Run YOLO prediction on this single enhanced/original image
        results = yolo.predict(
            source=input_img,
            imgsz=IMG_SIZE,
            conf=CONF_THRES,
            device=device,
            verbose=False,
        )

        if len(results) == 0:
            continue

        boxes = results[0].boxes
        if boxes is None or boxes.cls is None or boxes.cls.numel() == 0:
            continue

        cls_pred = boxes.cls.cpu().numpy().astype(int)
        conf_pred = boxes.conf.cpu().numpy()
        xywhn_pred = boxes.xywhn.cpu().numpy()  # normalized

        for c, score, box in zip(cls_pred, conf_pred, xywhn_pred):
            if c < 0 or c >= NUM_CLASSES:
                continue
            preds_by_class[c].append((img_id, float(score), box.astype(np.float32)))

    return preds_by_class


# -------------------------------------------------------------------
# 3) Compute per-class AP and mAP50
# -------------------------------------------------------------------

def evaluate(gts_by_class, preds_by_class):
    aps = []
    class_results = []

    for cls in range(NUM_CLASSES):
        preds = preds_by_class[cls]  # list of (img_id, score, box_xywh)
        gts_cls = deepcopy(gts_by_class[cls])

        # Count GT boxes for this class
        n_gt = sum(len(v) for v in gts_cls.values())
        if n_gt == 0:
            continue

        if len(preds) == 0:
            aps.append(0.0)
            class_results.append((cls, 0.0, n_gt, 0, 0))
            continue

        # Sort predictions by confidence descending
        preds.sort(key=lambda x: x[1], reverse=True)

        tp = np.zeros(len(preds), dtype=np.float32)
        fp = np.zeros(len(preds), dtype=np.float32)

        for i, (img_id, score, box_xywh) in enumerate(preds):
            gt_list = gts_cls.get(img_id, [])
            if len(gt_list) == 0:
                fp[i] = 1.0
                continue

            pred_xyxy = xywhn_to_xyxy(box_xywh)
            ious = np.array(
                [iou_xyxy(pred_xyxy, xywhn_to_xyxy(gt["bbox"])) for gt in gt_list],
                dtype=np.float32,
            )

            best_i = int(np.argmax(ious))
            best_iou = ious[best_i]

            if best_iou >= IOU_THRES and not gt_list[best_i]["used"]:
                tp[i] = 1.0
                gt_list[best_i]["used"] = True
            else:
                fp[i] = 1.0

        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(fp)
        rec = tp_cum / (n_gt + 1e-16)
        prec = tp_cum / (tp_cum + fp_cum + 1e-16)

        ap = compute_ap(rec, prec)
        aps.append(ap)

        n_pred = len(preds)
        class_results.append((cls, ap, n_gt, int(tp_cum[-1]), int(fp_cum[-1])))

    mAP50 = float(np.mean(aps)) if len(aps) > 0 else 0.0
    return mAP50, class_results


# -------------------------------------------------------------------
# MAIN
# -------------------------------------------------------------------

def main():
    mode = "DEM+YOLO" if USE_DEM else "Baseline YOLO"
    print(f"Evaluating on ExDark val – mode: {mode}")
    print("Loading ground truth...")
    image_paths, image_ids, gts_by_class = load_ground_truth()

    print(f"Val images: {len(image_paths)}")
    print("Collecting predictions...")
    preds_by_class = collect_predictions(image_paths, image_ids, use_dem=USE_DEM)

    print("Computing AP metrics...")
    mAP50, class_results = evaluate(gts_by_class, preds_by_class)

    print("\nPer-class AP@0.5:")
    for cls, ap, n_gt, tp, fp in class_results:
        print(
            f"  {cls:2d} ({CLASS_NAMES[cls]:9s}) | "
            f"GT: {n_gt:4d} | TP: {tp:4d} | FP: {fp:4d} | AP50: {ap:.4f}"
        )

    print(f"\nOverall mAP50 ({mode}): {mAP50:.4f}")


if __name__ == "__main__":
    main()
