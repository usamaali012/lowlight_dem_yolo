import argparse
import random
import shutil
from pathlib import Path
from typing import List, Tuple

from PIL import Image

# 12 ExDark classes
CLASS_NAMES = [
    "Bicycle",
    "Boat",
    "Bottle",
    "Bus",
    "Car",
    "Cat",
    "Chair",
    "Cup",
    "Dog",
    "Motorbike",
    "People",
    "Table",
]

# Use lowercase for robust matching (Bicycle / bicycle / BICYCLE etc.)
CLASS_TO_ID = {name.lower(): idx for idx, name in enumerate(CLASS_NAMES)}


def _parse_annotation_line(line: str):
    """
    Robustly parse a single line from an ExDark groundtruth txt file.

    We try TWO variants:
    1) Skip the first 16 characters (as in the official README)
    2) Use the full line (for versions that don't have the 16-char header)
    """
    line = line.strip()
    if not line:
        return None

    candidates = []
    # Variant 1: after skipping 16 chars (if long enough)
    if len(line) > 16:
        candidates.append(line[16:].strip())
    # Variant 2: full line as-is
    candidates.append(line)

    for text in candidates:
        if not text:
            continue
        parts = text.split()
        if len(parts) < 5:
            continue

        cls_raw = parts[0]
        key = cls_raw.lower()
        if key not in CLASS_TO_ID:
            # Not one of our 12 classes
            continue

        try:
            l = float(parts[1])
            t = float(parts[2])
            w = float(parts[3])
            h = float(parts[4])
        except ValueError:
            continue

        cls_id = CLASS_TO_ID[key]
        return cls_id, l, t, w, h

    return None


def parse_annotation_file(anno_path: Path) -> List[Tuple[int, float, float, float, float]]:
    """
    Parse one ExDark annotation file into a list of
    (cls_id, l, t, w, h) in pixel coordinates.
    """
    boxes: List[Tuple[int, float, float, float, float]] = []
    if not anno_path or not anno_path.is_file():
        return boxes

    with anno_path.open("r") as f:
        for line in f:
            parsed = _parse_annotation_line(line)
            if parsed is not None:
                boxes.append(parsed)

    return boxes


def convert_sample(
    img_path: Path,
    class_name: str,
    gt_root: Path,
    out_images_dir: Path,
    out_labels_dir: Path,
):
    """
    Convert a single image + annotation to YOLO format and copy the image.
    """
    out_images_dir.mkdir(parents=True, exist_ok=True)
    out_labels_dir.mkdir(parents=True, exist_ok=True)

    # Copy the image
    out_img_path = out_images_dir / img_path.name
    shutil.copy2(img_path, out_img_path)

    # Image size
    with Image.open(img_path) as im:
        w_img, h_img = im.size

    # Groundtruth filename patterns:
    #   Most ExDark packs them as "<image_name>.txt" where image_name includes '.jpg'
    #   e.g. 2015_00653.jpg.txt
    #   Fallback: "<stem>.txt" (2015_00653.txt)
    anno_path_1 = gt_root / class_name / f"{img_path.name}.txt"
    anno_path_2 = gt_root / class_name / f"{img_path.stem}.txt"

    if anno_path_1.is_file():
        anno_path = anno_path_1
    elif anno_path_2.is_file():
        anno_path = anno_path_2
    else:
        anno_path = None

    boxes = parse_annotation_file(anno_path)

    # YOLO label filename: <stem>.txt
    out_label_path = out_labels_dir / (img_path.stem + ".txt")

    with out_label_path.open("w") as f_out:
        for cls_id, l, t, bw, bh in boxes:
            # Convert [l, t, w, h] in pixels -> YOLO [xc, yc, w, h] normalized
            xc = (l + bw / 2.0) / w_img
            yc = (t + bh / 2.0) / h_img
            ww = bw / w_img
            hh = bh / h_img

            # Clamp to [0, 1]
            xc = min(max(xc, 0.0), 1.0)
            yc = min(max(yc, 0.0), 1.0)
            ww = min(max(ww, 0.0), 1.0)
            hh = min(max(hh, 0.0), 1.0)

            f_out.write(f"{cls_id} {xc:.6f} {yc:.6f} {ww:.6f} {hh:.6f}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Convert ExDark annotations to YOLO format and create train/val/test splits."
    )
    parser.add_argument(
        "--exdark_root",
        type=str,
        default="data/ExDark_raw",
        help="Path to ExDark root containing 'Dataset' and 'Groundtruth' folders.",
    )
    parser.add_argument(
        "--out_root",
        type=str,
        default="data/ExDark_yolo",
        help="Output root for YOLO-style dataset.",
    )
    parser.add_argument(
        "--train_per_class",
        type=int,
        default=250,
        help="Number of training images per class.",
    )
    parser.add_argument(
        "--val_per_class",
        type=int,
        default=150,
        help="Number of validation images per class.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible splits.",
    )

    args = parser.parse_args()

    exdark_root = Path(args.exdark_root)
    dataset_root = exdark_root / "Dataset"
    gt_root = exdark_root / "Groundtruth"
    out_root = Path(args.out_root)

    if not dataset_root.is_dir() or not gt_root.is_dir():
        raise RuntimeError(
            f"Expected 'Dataset' and 'Groundtruth' inside {exdark_root}. "
            f"Found Dataset={dataset_root.exists()}, Groundtruth={gt_root.exists()}"
        )

    random.seed(args.seed)

    # 1) Gather images per class
    samples_by_class = {}
    for cls_name in CLASS_NAMES:
        class_img_dir = dataset_root / cls_name
        if not class_img_dir.is_dir():
            raise RuntimeError(f"Missing class folder: {class_img_dir}")

        image_paths = sorted(
            [
                p
                for p in class_img_dir.iterdir()
                if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]
            ]
        )

        if len(image_paths) == 0:
            raise RuntimeError(f"No images found in {class_img_dir}")

        random.shuffle(image_paths)
        samples_by_class[cls_name] = image_paths
        print(f"Class {cls_name}: {len(image_paths)} images")

    # 2) Split per class into train / val / test
    train_samples = []
    val_samples = []
    test_samples = []

    for cls_name, img_paths in samples_by_class.items():
        n_total = len(img_paths)
        n_train = min(args.train_per_class, n_total)
        n_val = min(args.val_per_class, max(0, n_total - n_train))
        n_test = n_total - n_train - n_val

        train_imgs = [(p, cls_name) for p in img_paths[:n_train]]
        val_imgs = [(p, cls_name) for p in img_paths[n_train : n_train + n_val]]
        test_imgs = [(p, cls_name) for p in img_paths[n_train + n_val :]]

        train_samples.extend(train_imgs)
        val_samples.extend(val_imgs)
        test_samples.extend(test_imgs)

        print(
            f"Class {cls_name}: train={len(train_imgs)}, "
            f"val={len(val_imgs)}, test={len(test_imgs)}"
        )

    # 3) Convert each split
    for split_name, samples in [
        ("train", train_samples),
        ("val", val_samples),
        ("test", test_samples),
    ]:
        out_images_dir = out_root / "images" / split_name
        out_labels_dir = out_root / "labels" / split_name

        print(f"\nConverting {split_name} split with {len(samples)} images...")
        for img_path, cls_name in samples:
            convert_sample(
                img_path=img_path,
                class_name=cls_name,
                gt_root=gt_root,
                out_images_dir=out_images_dir,
                out_labels_dir=out_labels_dir,
            )

    # 4) Write YOLO data.yaml
    out_root.mkdir(parents=True, exist_ok=True)
    data_yaml = out_root / "exdark.yaml"
    with data_yaml.open("w") as f:
        f.write("path: .\n")
        f.write("train: images/train\n")
        f.write("val: images/val\n")
        f.write("test: images/test\n")
        f.write(f"nc: {len(CLASS_NAMES)}\n")
        f.write("names:\n")
        for i, name in enumerate(CLASS_NAMES):
            f.write(f"  {i}: {name}\n")

    print("\nDone. YOLO dataset created at:", out_root)
    print("YOLO data config written to:", data_yaml)


if __name__ == "__main__":
    main()
