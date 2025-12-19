"""
BDD100K Generalization Test & Failure Analysis
Tests trained YOLOv8 model on BDD100K night images and performs failure analysis.
"""

import os
import sys
import shutil
from pathlib import Path
from typing import List, Tuple

# =============================================================================
# CONFIGURATION - UPDATE THESE PATHS
# =============================================================================

# Path to trained model (from 2_train_baseline.py)
MODEL_PATH = r"c:\Users\shehe\Documents\Projects\DEM-YOLO\runs\detect\baseline_exdark\weights\best.pt"

# Path to BDD100K night images folder
BDD_IMAGES_DIR = r"c:\Users\shehe\Documents\Projects\DEM-YOLO\bdd100k_night"

# Output directories
OUTPUT_DIR = r"c:\Users\shehe\Documents\Projects\DEM-YOLO\results"
INFERENCE_DIR = os.path.join(OUTPUT_DIR, "bdd_inferences")
FAILURES_DIR = os.path.join(OUTPUT_DIR, "failures")

# Inference settings
CONFIDENCE_THRESHOLD = 0.25  # Main detection threshold
LOW_CONFIDENCE_THRESHOLD = 0.25  # For failure analysis (detections below this are "failures")
MAX_FAILURE_SAMPLES = 10  # Number of failure cases to save

# Class names (must match training)
CLASS_NAMES = {
    0: "Bicycle",
    1: "Boat",
    2: "Bottle",
    3: "Bus",
    4: "Car",
    5: "Cat",
    6: "Chair",
    7: "Cup",
    8: "Dog",
    9: "Motorbike",
    10: "People",
    11: "Table",
}


def check_hardware():
    """Check CUDA availability."""
    print("=" * 60)
    print("HARDWARE CHECK")
    print("=" * 60)
    
    try:
        import torch
        cuda_available = torch.cuda.is_available()
        print(f"\n  CUDA Available: {cuda_available}")
        
        if cuda_available:
            gpu_name = torch.cuda.get_device_name(0)
            print(f"  GPU: {gpu_name}")
            print("  ✓ Inference will run on GPU")
        else:
            print("  ⚠ Inference will run on CPU (slower)")
        
        return cuda_available
    except Exception as e:
        print(f"  Error checking hardware: {e}")
        return False


def validate_paths():
    """Validate that required paths exist."""
    print("\n" + "=" * 60)
    print("PATH VALIDATION")
    print("=" * 60)
    
    model_path = Path(MODEL_PATH)
    bdd_dir = Path(BDD_IMAGES_DIR)
    
    errors = []
    
    if not model_path.exists():
        errors.append(f"  ✗ Model not found: {model_path}")
        print(f"  ✗ Model not found: {model_path}")
        print("    → Run 2_train_baseline.py first!")
    else:
        print(f"  ✓ Model found: {model_path}")
    
    if not bdd_dir.exists():
        errors.append(f"  ✗ BDD100K images not found: {bdd_dir}")
        print(f"  ✗ BDD100K images not found: {bdd_dir}")
        print("    → Download BDD100K night images and place in this folder")
    else:
        image_count = len(list(bdd_dir.glob('*')))
        print(f"  ✓ BDD100K folder found: {bdd_dir} ({image_count} files)")
    
    return len(errors) == 0


def setup_output_dirs():
    """Create output directories."""
    print("\n" + "=" * 60)
    print("SETTING UP OUTPUT DIRECTORIES")
    print("=" * 60)
    
    # Clean and recreate directories
    for dir_path in [INFERENCE_DIR, FAILURES_DIR]:
        dir_path = Path(dir_path)
        if dir_path.exists():
            shutil.rmtree(dir_path)
        dir_path.mkdir(parents=True, exist_ok=True)
        print(f"  Created: {dir_path}")


def analyze_detections(results, image_path: Path) -> Tuple[bool, str]:
    """
    Analyze detection results to identify failures.
    
    A "failure" is defined as:
    1. No detections at all (potential miss)
    2. Only low-confidence detections (conf < LOW_CONFIDENCE_THRESHOLD)
    3. Very few detections in a scene that likely has more objects
    
    Returns:
        Tuple of (is_failure, failure_reason)
    """
    if results is None or len(results) == 0:
        return True, "No detections"
    
    # Get detection data
    boxes = results[0].boxes
    
    if boxes is None or len(boxes) == 0:
        return True, "No detections"
    
    confidences = boxes.conf.cpu().numpy()
    classes = boxes.cls.cpu().numpy().astype(int)
    
    # Check for low confidence detections
    max_conf = max(confidences) if len(confidences) > 0 else 0
    avg_conf = sum(confidences) / len(confidences) if len(confidences) > 0 else 0
    
    if max_conf < LOW_CONFIDENCE_THRESHOLD:
        return True, f"All low confidence (max: {max_conf:.2f})"
    
    if avg_conf < LOW_CONFIDENCE_THRESHOLD:
        return True, f"Low average confidence ({avg_conf:.2f})"
    
    # Check for very low number of detections (potential misses)
    if len(confidences) == 1 and max_conf < 0.5:
        return True, f"Single uncertain detection (conf: {max_conf:.2f})"
    
    return False, ""


def run_inference():
    """Run inference on BDD100K night images."""
    print("\n" + "=" * 60)
    print("RUNNING INFERENCE ON BDD100K NIGHT IMAGES")
    print("=" * 60)
    
    try:
        from ultralytics import YOLO
        import cv2
    except ImportError as e:
        print(f"\n  ERROR: Missing dependency: {e}")
        print("  Install with: pip install ultralytics opencv-python")
        sys.exit(1)
    
    # Load model
    print(f"\n  Loading model: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)
    
    # Get list of images
    bdd_dir = Path(BDD_IMAGES_DIR)
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
    images = [f for f in bdd_dir.iterdir() 
              if f.suffix.lower() in image_extensions]
    
    if not images:
        print(f"\n  ERROR: No images found in {bdd_dir}")
        return
    
    print(f"  Found {len(images)} images to process")
    
    # Statistics
    total_images = len(images)
    total_detections = 0
    failure_images = []
    class_counts = {i: 0 for i in range(12)}
    
    # Progress tracking
    print("\n  Processing images...")
    
    for idx, img_path in enumerate(images):
        # Print progress every 10 images
        if (idx + 1) % 10 == 0 or idx == 0:
            print(f"    Processing {idx + 1}/{total_images}: {img_path.name}")
        
        # Run inference
        results = model.predict(
            source=str(img_path),
            conf=CONFIDENCE_THRESHOLD,
            save=False,  # We'll save manually for more control
            verbose=False,
        )
        
        # Count detections
        if results and len(results) > 0:
            boxes = results[0].boxes
            if boxes is not None:
                num_detections = len(boxes)
                total_detections += num_detections
                
                # Count per class
                for cls in boxes.cls.cpu().numpy().astype(int):
                    if cls in class_counts:
                        class_counts[cls] += 1
        
        # Analyze for failures
        is_failure, failure_reason = analyze_detections(results, img_path)
        if is_failure:
            failure_images.append((img_path, failure_reason, results))
        
        # Save annotated image to inference folder
        try:
            # Get annotated image from results
            annotated_img = results[0].plot()  # Returns numpy array with annotations
            
            # Save to inference directory
            output_path = Path(INFERENCE_DIR) / img_path.name
            cv2.imwrite(str(output_path), annotated_img)
        except Exception as e:
            print(f"    Warning: Could not save {img_path.name}: {e}")
    
    # Print statistics
    print("\n" + "=" * 60)
    print("INFERENCE STATISTICS")
    print("=" * 60)
    print(f"\n  Total images processed: {total_images}")
    print(f"  Total detections: {total_detections}")
    print(f"  Average detections per image: {total_detections / total_images:.2f}")
    
    print("\n  Detections by class:")
    for cls_id, count in sorted(class_counts.items()):
        if count > 0:
            cls_name = CLASS_NAMES.get(cls_id, f"Class_{cls_id}")
            print(f"    {cls_name}: {count}")
    
    print(f"\n  Potential failures identified: {len(failure_images)}")
    
    return failure_images


def save_failure_analysis(failure_images: List[Tuple]):
    """Save failure cases for report analysis."""
    print("\n" + "=" * 60)
    print("FAILURE ANALYSIS - SAVING SAMPLES FOR REPORT")
    print("=" * 60)
    
    if not failure_images:
        print("\n  No failures to analyze!")
        return
    
    try:
        import cv2
    except ImportError:
        print("  ERROR: OpenCV not installed. Install with: pip install opencv-python")
        return
    
    # Select up to MAX_FAILURE_SAMPLES failures
    selected_failures = failure_images[:MAX_FAILURE_SAMPLES]
    
    print(f"\n  Saving {len(selected_failures)} failure samples to: {FAILURES_DIR}")
    
    # Create a summary file
    summary_path = Path(FAILURES_DIR) / "failure_analysis.txt"
    
    with open(summary_path, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("FAILURE ANALYSIS SUMMARY\n")
        f.write("ExDark-trained YOLOv8n on BDD100K Night Images\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Total failures identified: {len(failure_images)}\n")
        f.write(f"Samples saved: {len(selected_failures)}\n\n")
        f.write("-" * 60 + "\n")
        f.write("SAVED FAILURE CASES:\n")
        f.write("-" * 60 + "\n\n")
        
        for idx, (img_path, reason, results) in enumerate(selected_failures):
            # Save annotated image
            try:
                if results and len(results) > 0:
                    annotated_img = results[0].plot()
                else:
                    # If no results, just copy original image
                    annotated_img = cv2.imread(str(img_path))
                
                output_name = f"failure_{idx + 1}_{img_path.stem}{img_path.suffix}"
                output_path = Path(FAILURES_DIR) / output_name
                cv2.imwrite(str(output_path), annotated_img)
                
                # Write to summary
                f.write(f"{idx + 1}. {img_path.name}\n")
                f.write(f"   Reason: {reason}\n")
                f.write(f"   Saved as: {output_name}\n\n")
                
                print(f"    Saved: {output_name} - {reason}")
                
            except Exception as e:
                f.write(f"{idx + 1}. {img_path.name}\n")
                f.write(f"   Reason: {reason}\n")
                f.write(f"   Error saving: {e}\n\n")
    
    print(f"\n  Summary saved to: {summary_path}")
    
    # Print analysis insights
    print("\n" + "-" * 60)
    print("FAILURE INSIGHTS FOR REPORT:")
    print("-" * 60)
    
    # Group failures by reason
    reason_counts = {}
    for _, reason, _ in failure_images:
        reason_type = reason.split('(')[0].strip()
        reason_counts[reason_type] = reason_counts.get(reason_type, 0) + 1
    
    print("\n  Failure breakdown:")
    for reason, count in sorted(reason_counts.items(), key=lambda x: -x[1]):
        print(f"    {reason}: {count} cases")
    
    print("\n  Possible explanations for failures:")
    print("    - Domain shift between ExDark and BDD100K")
    print("    - Different object scales in driving vs indoor scenes")
    print("    - Lighting conditions and camera angles differ")
    print("    - Limited training data for certain classes")


def main():
    """Main execution function."""
    print("=" * 60)
    print("BDD100K GENERALIZATION TEST - EXPERIMENT A")
    print("Author: Sheheryar (Baseline Lead)")
    print("=" * 60)
    
    # Step 1: Hardware check
    check_hardware()
    
    # Step 2: Validate paths
    if not validate_paths():
        print("\n  Please fix the paths and try again.")
        print("\n  Make sure you have:")
        print("    1. Trained the model (run 2_train_baseline.py)")
        print("    2. Downloaded BDD100K night images")
        sys.exit(1)
    
    # Step 3: Setup output directories
    setup_output_dirs()
    
    # Step 4: Run inference
    try:
        failure_images = run_inference()
    except Exception as e:
        print(f"\n  ERROR during inference: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # Step 5: Failure analysis
    if failure_images:
        save_failure_analysis(failure_images)
    
    # Final summary
    print("\n" + "=" * 60)
    print("GENERALIZATION TEST COMPLETE!")
    print("=" * 60)
    print(f"\n  Output locations:")
    print(f"    Annotated images: {INFERENCE_DIR}")
    print(f"    Failure analysis: {FAILURES_DIR}")
    print("\n  Use these for your report!")


if __name__ == "__main__":
    main()
