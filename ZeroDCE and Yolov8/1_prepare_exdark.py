"""
Converts ExDark annotations to YOLO format and creates train/val/test splits.
"""

import os
import shutil
import random
from pathlib import Path
from typing import Dict, List, Tuple

# =============================================================================
# CONFIGURATION - UPDATE THESE PATHS
# =============================================================================

# Path to your ExDark dataset root folder (images)
# Structure: ExDark/ClassName/image.jpg
EXDARK_IMAGES_ROOT = r"c:\Users\shehe\Documents\Projects\DEM-YOLO\ExDark"

# Path to ExDark annotations folder (separate from images)
# Structure: ExDark_Annno/ExDark_Annno/ClassName/image.jpg.txt
EXDARK_ANNOT_ROOT = r"c:\Users\shehe\Documents\Projects\DEM-YOLO\ExDark_Annno\ExDark_Annno"

# Output directory for YOLO-formatted dataset
OUTPUT_DIR = r"c:\Users\shehe\Documents\Projects\DEM-YOLO\exdark_yolo"

# =============================================================================
# CLASS MAPPING (ExDark folder name -> YOLO class ID)
# =============================================================================
CLASS_MAPPING: Dict[str, int] = {
    "Bicycle": 0,
    "Boat": 1,
    "Bottle": 2,
    "Bus": 3,
    "Car": 4,
    "Cat": 5,
    "Chair": 6,
    "Cup": 7,
    "Dog": 8,
    "Motorbike": 9,
    "People": 10,
    "Table": 11,
}

# Split ratios
TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10

# Random seed for reproducibility
RANDOM_SEED = 42


def parse_exdark_annotation(annotation_path: Path, img_width: int, img_height: int, class_id: int) -> List[str]:
    """
    Parse ExDark annotation file and convert to YOLO format.
    
    ExDark format (per line): class_name left top right bottom [difficulty] [other_attributes...]
    YOLO format: class_id x_center y_center width height (normalized 0-1)
    
    Args:
        annotation_path: Path to the annotation .txt file
        img_width: Image width in pixels
        img_height: Image height in pixels
        class_id: YOLO class ID for this annotation
    
    Returns:
        List of YOLO format annotation lines
    """
    yolo_annotations = []
    
    if not annotation_path.exists():
        return yolo_annotations
    
    try:
        with open(annotation_path, 'r', encoding='utf-8', errors='ignore') as f:
            lines = f.readlines()
    except Exception as e:
        print(f"  Warning: Could not read {annotation_path}: {e}")
        return yolo_annotations
    
    for line_num, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue
        
        parts = line.split()
        
        # Skip header lines or malformed lines
        # ExDark annotations have: classname left top right bottom [optional fields]
        if len(parts) < 5:
            continue
        
        # First part is class name, try to parse bounding box from remaining parts
        try:
            # Try to find 4 consecutive numbers for bbox
            # Format: classname left top right bottom
            left = float(parts[1])
            top = float(parts[2])
            right = float(parts[3])
            bottom = float(parts[4])
            
            # Validate bbox coordinates
            if left >= right or top >= bottom:
                continue
            if left < 0 or top < 0 or right > img_width or bottom > img_height:
                # Clip to image bounds
                left = max(0, left)
                top = max(0, top)
                right = min(img_width, right)
                bottom = min(img_height, bottom)
            
            # Convert to YOLO format (normalized center coordinates)
            x_center = ((left + right) / 2) / img_width
            y_center = ((top + bottom) / 2) / img_height
            bbox_width = (right - left) / img_width
            bbox_height = (bottom - top) / img_height
            
            # Clamp to valid range [0, 1]
            x_center = max(0, min(1, x_center))
            y_center = max(0, min(1, y_center))
            bbox_width = max(0, min(1, bbox_width))
            bbox_height = max(0, min(1, bbox_height))
            
            # Skip tiny boxes
            if bbox_width < 0.001 or bbox_height < 0.001:
                continue
            
            yolo_line = f"{class_id} {x_center:.6f} {y_center:.6f} {bbox_width:.6f} {bbox_height:.6f}"
            yolo_annotations.append(yolo_line)
            
        except (ValueError, IndexError):
            # Skip lines that don't have valid bbox format
            continue
    
    return yolo_annotations


def get_image_dimensions(image_path: Path) -> Tuple[int, int]:
    """
    Get image dimensions without loading the full image.
    Falls back to PIL if needed.
    
    Returns:
        Tuple of (width, height)
    """
    try:
        from PIL import Image
        with Image.open(image_path) as img:
            return img.size  # (width, height)
    except ImportError:
        print("Warning: PIL not installed. Please install: pip install Pillow")
        # Return default size as fallback
        return (640, 480)
    except Exception as e:
        print(f"  Warning: Could not read image dimensions for {image_path}: {e}")
        return (640, 480)


def collect_samples(images_root: Path, annot_root: Path) -> List[Tuple[Path, Path, int]]:
    """
    Collect all image-annotation pairs from ExDark dataset.
    
    Args:
        images_root: Path to ExDark images folder (ExDark/ClassName/image.jpg)
        annot_root: Path to ExDark annotations folder (ExDark_Annno/ClassName/image.jpg.txt)
    
    Returns:
        List of tuples: (image_path, annotation_path, class_id)
    """
    samples = []
    
    for class_name, class_id in CLASS_MAPPING.items():
        img_class_dir = images_root / class_name
        annot_class_dir = annot_root / class_name
        
        if not img_class_dir.exists():
            print(f"Warning: Image class directory not found: {img_class_dir}")
            continue
        
        if not annot_class_dir.exists():
            print(f"Warning: Annotation class directory not found: {annot_class_dir}")
            continue
        
        # Find all image files
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif'}
        
        for img_path in img_class_dir.iterdir():
            if img_path.suffix.lower() in image_extensions:
                # ExDark annotation naming: image.ext.txt (e.g., 2015_00001.jpg.txt)
                annotation_filename = img_path.name + ".txt"
                annotation_path = annot_class_dir / annotation_filename
                
                if annotation_path.exists():
                    samples.append((img_path, annotation_path, class_id))
                else:
                    # Try alternate naming without extension
                    alt_annotation = annot_class_dir / (img_path.stem + ".txt")
                    if alt_annotation.exists():
                        samples.append((img_path, alt_annotation, class_id))
    
    return samples


def create_yolo_dataset(samples: List[Tuple[Path, Path, int]], output_dir: Path):
    """
    Create YOLO-formatted dataset with train/val/test splits.
    """
    # Shuffle and split
    random.seed(RANDOM_SEED)
    random.shuffle(samples)
    
    n_total = len(samples)
    n_train = int(n_total * TRAIN_RATIO)
    n_val = int(n_total * VAL_RATIO)
    
    train_samples = samples[:n_train]
    val_samples = samples[n_train:n_train + n_val]
    test_samples = samples[n_train + n_val:]
    
    print(f"\nDataset Split:")
    print(f"  Total samples: {n_total}")
    print(f"  Train: {len(train_samples)} ({len(train_samples)/n_total*100:.1f}%)")
    print(f"  Val:   {len(val_samples)} ({len(val_samples)/n_total*100:.1f}%)")
    print(f"  Test:  {len(test_samples)} ({len(test_samples)/n_total*100:.1f}%)")
    
    # Create directory structure
    splits = {
        'train': train_samples,
        'val': val_samples,
        'test': test_samples,
    }
    
    for split_name, split_samples in splits.items():
        img_dir = output_dir / split_name / "images"
        label_dir = output_dir / split_name / "labels"
        
        img_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\nProcessing {split_name} split...")
        success_count = 0
        skip_count = 0
        
        for img_path, annotation_path, class_id in split_samples:
            # Get image dimensions
            img_width, img_height = get_image_dimensions(img_path)
            
            # Parse and convert annotations
            yolo_annotations = parse_exdark_annotation(
                annotation_path, img_width, img_height, class_id
            )
            
            if not yolo_annotations:
                skip_count += 1
                continue
            
            # Copy image to output directory
            # Use unique name to avoid collisions
            unique_name = f"{class_id}_{img_path.stem}"
            dest_img_path = img_dir / (unique_name + img_path.suffix.lower())
            dest_label_path = label_dir / (unique_name + ".txt")
            
            try:
                shutil.copy2(img_path, dest_img_path)
                
                # Write YOLO annotation
                with open(dest_label_path, 'w') as f:
                    f.write('\n'.join(yolo_annotations))
                
                success_count += 1
            except Exception as e:
                print(f"  Error copying {img_path}: {e}")
                skip_count += 1
        
        print(f"  Processed: {success_count}, Skipped: {skip_count}")
    
    return output_dir


def create_yaml_config(output_dir: Path):
    """
    Create YOLO dataset configuration YAML file with ABSOLUTE paths.
    """
    yaml_content = f"""# ExDark Dataset Configuration for YOLOv8
# Auto-generated by 1_prepare_exdark.py
# Author: Sheheryar (Baseline Lead - Experiment A)

# ABSOLUTE paths to avoid FileNotFoundError
path: {output_dir.as_posix()}
train: {(output_dir / 'train' / 'images').as_posix()}
val: {(output_dir / 'val' / 'images').as_posix()}
test: {(output_dir / 'test' / 'images').as_posix()}

# Number of classes
nc: 12

# Class names (order matters - must match class IDs)
names:
  0: Bicycle
  1: Boat
  2: Bottle
  3: Bus
  4: Car
  5: Cat
  6: Chair
  7: Cup
  8: Dog
  9: Motorbike
  10: People
  11: Table
"""
    
    yaml_path = output_dir / "exdark.yaml"
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)
    
    print(f"\nYAML config saved to: {yaml_path}")
    
    # Also save to project root for easy access
    project_yaml = Path(OUTPUT_DIR).parent / "exdark.yaml"
    with open(project_yaml, 'w') as f:
        f.write(yaml_content)
    print(f"YAML config also saved to: {project_yaml}")
    
    return yaml_path


def main():
    """Main execution function."""
    print("=" * 60)
    print("ExDark Dataset Preparation for YOLOv8")
    print("Author: Sheheryar (Baseline Lead - Experiment A)")
    print("=" * 60)
    
    images_root = Path(EXDARK_IMAGES_ROOT)
    annot_root = Path(EXDARK_ANNOT_ROOT)
    output_dir = Path(OUTPUT_DIR)
    
    # Validate input directories
    if not images_root.exists():
        print(f"\nERROR: ExDark images directory not found!")
        print(f"Expected path: {images_root}")
        print("\nPlease download ExDark dataset.")
        return
    
    if not annot_root.exists():
        print(f"\nERROR: ExDark annotations directory not found!")
        print(f"Expected path: {annot_root}")
        print("\nPlease download ExDark annotations.")
        return
    
    print(f"\nImages directory: {images_root}")
    print(f"Annotations directory: {annot_root}")
    print(f"Output directory: {output_dir}")
    
    # Clean output directory if exists
    if output_dir.exists():
        print("\nCleaning existing output directory...")
        shutil.rmtree(output_dir)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Collect samples
    print("\nCollecting image-annotation pairs...")
    samples = collect_samples(images_root, annot_root)
    
    if not samples:
        print("\nERROR: No valid samples found!")
        print("Please check the ExDark directory structure.")
        print("Expected: ExDark/ClassName/image.jpg")
        print("         ExDark_Annno/ExDark_Annno/ClassName/image.jpg.txt")
        return
    
    print(f"Found {len(samples)} samples across {len(CLASS_MAPPING)} classes")
    
    # Create YOLO dataset
    print("\nConverting to YOLO format...")
    create_yolo_dataset(samples, output_dir)
    
    # Create YAML config
    create_yaml_config(output_dir)
    
    print("\n" + "=" * 60)
    print("Dataset preparation complete!")
    print("=" * 60)
    print(f"\nNext step: Run 2_train_baseline.py to start training")


if __name__ == "__main__":
    main()
