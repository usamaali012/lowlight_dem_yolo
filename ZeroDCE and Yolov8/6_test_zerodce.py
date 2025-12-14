"""
BDD100K Generalization Test for Zero-DCE Enhanced Model

IMPORTANT: This script enhances BDD100K images with Zero-DCE BEFORE feeding to YOLO.
This ensures fair comparison since the model was trained on enhanced images.
"""

import os
import shutil
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

# =============================================================================
# CONFIGURATION - RANA'S EXPERIMENT B
# =============================================================================

# Path to trained model (from 5_train_zerodce.py)
MODEL_PATH = r"c:\Users\shehe\Documents\Projects\DEM-YOLO\runs_rana\zerodce_enhanced\weights\best.pt"

# Zero-DCE weights for enhancement
ZERODCE_WEIGHTS = r"c:\Users\shehe\Documents\Projects\DEM-YOLO\Zero-DCE\Snapshots\Epoch99.pth"

# BDD100K night images folder
BDD100K_FOLDER = r"c:\Users\shehe\Documents\Projects\DEM-YOLO\bdd100k_night"

# Output directories - CLEARLY MARKED AS RANA'S
OUTPUT_DIR = r"c:\Users\shehe\Documents\Projects\DEM-YOLO\results_rana"
INFERENCE_DIR = "bdd_inferences_zerodce"
FAILURES_DIR = "failures_zerodce"
ENHANCED_DIR = "bdd_enhanced_zerodce"  # NEW: save enhanced images here


# Inference settings
CONFIDENCE_THRESHOLD = 0.25
LOW_CONFIDENCE_THRESHOLD = 0.4
MAX_FAILURE_SAMPLES = 10

# Enhancement settings
RESIZE_FOR_ENHANCEMENT = (512, 512)  # Resize for Zero-DCE to prevent OOM
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# =============================================================================
# ZERO-DCE MODEL ARCHITECTURE (copied from 4_preprocess_zerodce.py)
# =============================================================================

class enhance_net_nopool(nn.Module):
    """Zero-DCE Network for low-light image enhancement."""
    
    def __init__(self):
        super(enhance_net_nopool, self).__init__()
        
        self.relu = nn.ReLU(inplace=True)
        number_f = 32
        
        self.e_conv1 = nn.Conv2d(3, number_f, 3, 1, 1, bias=True)
        self.e_conv2 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv3 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv4 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv5 = nn.Conv2d(number_f * 2, number_f, 3, 1, 1, bias=True)
        self.e_conv6 = nn.Conv2d(number_f * 2, number_f, 3, 1, 1, bias=True)
        self.e_conv7 = nn.Conv2d(number_f * 2, 24, 3, 1, 1, bias=True)
        
    def forward(self, x):
        x1 = self.relu(self.e_conv1(x))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3))
        
        x5 = self.relu(self.e_conv5(torch.cat([x3, x4], 1)))
        x6 = self.relu(self.e_conv6(torch.cat([x2, x5], 1)))
        
        x_r = torch.tanh(self.e_conv7(torch.cat([x1, x6], 1)))
        
        r1, r2, r3, r4, r5, r6, r7, r8 = torch.split(x_r, 3, dim=1)
        
        enhance_image = x + r1 * (torch.pow(x, 2) - x)
        enhance_image = enhance_image + r2 * (torch.pow(enhance_image, 2) - enhance_image)
        enhance_image = enhance_image + r3 * (torch.pow(enhance_image, 2) - enhance_image)
        enhance_image = enhance_image + r4 * (torch.pow(enhance_image, 2) - enhance_image)
        enhance_image = enhance_image + r5 * (torch.pow(enhance_image, 2) - enhance_image)
        enhance_image = enhance_image + r6 * (torch.pow(enhance_image, 2) - enhance_image)
        enhance_image = enhance_image + r7 * (torch.pow(enhance_image, 2) - enhance_image)
        enhance_image = enhance_image + r8 * (torch.pow(enhance_image, 2) - enhance_image)
        
        enhance_image = torch.clamp(enhance_image, 0, 1)
        
        return x_r, enhance_image, x


def load_zerodce_model(weights_path: str, device: str):
    """Load Zero-DCE model with pretrained weights."""
    model = enhance_net_nopool()
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model = model.to(device)
    model.eval()
    return model


def enhance_image_tensor(zerodce_model, image_path: Path, device: str) -> np.ndarray:
    """
    Enhance a single image using Zero-DCE.
    Returns enhanced image as numpy array (H, W, 3) in BGR format for OpenCV.
    """
    # Load image
    img = Image.open(image_path).convert('RGB')
    original_size = img.size  # (W, H)
    
    # Resize for enhancement
    img_resized = img.resize(RESIZE_FOR_ENHANCEMENT, Image.BILINEAR)
    
    # Convert to tensor
    img_np = np.asarray(img_resized) / 255.0
    img_tensor = torch.from_numpy(img_np).float()
    img_tensor = img_tensor.permute(2, 0, 1)  # HWC -> CHW
    img_tensor = img_tensor.unsqueeze(0).to(device)  # Add batch dim
    
    # Enhance
    with torch.no_grad():
        _, enhanced, _ = zerodce_model(img_tensor)
    
    # Convert back to numpy
    enhanced_np = enhanced.squeeze(0).permute(1, 2, 0).cpu().numpy()  # CHW -> HWC
    enhanced_np = (enhanced_np * 255).astype(np.uint8)
    
    # Resize back to original size
    enhanced_pil = Image.fromarray(enhanced_np)
    enhanced_pil = enhanced_pil.resize(original_size, Image.BILINEAR)
    enhanced_np = np.asarray(enhanced_pil)
    
    # Convert RGB to BGR for OpenCV/YOLO
    enhanced_bgr = cv2.cvtColor(enhanced_np, cv2.COLOR_RGB2BGR)
    
    return enhanced_bgr


# =============================================================================
# MAIN TEST SCRIPT
# =============================================================================

def check_requirements():
    """Check all requirements."""
    print("=" * 60)
    print("BDD100K GENERALIZATION TEST - EXPERIMENT B (ZERO-DCE)")
    print("Author: Rana (Two-Stage Method Lead)")
    print("=" * 60)
    print("\n  ** TWO-STAGE PIPELINE: Zero-DCE Enhancement → YOLO Detection **")
    
    # Check CUDA
    print("\n" + "=" * 60)
    print("HARDWARE CHECK")
    print("=" * 60)
    
    cuda_available = torch.cuda.is_available()
    if cuda_available:
        print(f"\n  ✓ CUDA Available: {torch.cuda.get_device_name(0)}")
    else:
        print("\n  ⚠ CUDA not available, using CPU")
    
    # Check YOLO model
    print("\n" + "=" * 60)
    print("MODEL CHECK")
    print("=" * 60)
    
    model_path = Path(MODEL_PATH)
    if not model_path.exists():
        print(f"\n  ✗ YOLO model not found: {model_path}")
        print("  Run 5_train_zerodce.py first!")
        return False
    else:
        print(f"\n  ✓ YOLO model: {model_path}")
    
    # Check Zero-DCE weights
    zerodce_path = Path(ZERODCE_WEIGHTS)
    if not zerodce_path.exists():
        print(f"\n  ✗ Zero-DCE weights not found: {zerodce_path}")
        return False
    else:
        print(f"  ✓ Zero-DCE weights: {zerodce_path}")
    
    # Check BDD100K folder
    print("\n" + "=" * 60)
    print("DATASET CHECK")
    print("=" * 60)
    
    bdd_path = Path(BDD100K_FOLDER)
    if not bdd_path.exists():
        print(f"\n  ✗ BDD100K folder not found: {bdd_path}")
        return False
    else:
        images = list(bdd_path.glob("*.jpg")) + list(bdd_path.glob("*.png"))
        print(f"\n  ✓ BDD100K folder: {len(images)} images")
    
    return True


def run_inference():
    """Run inference on BDD100K images with Zero-DCE enhancement."""
    from ultralytics import YOLO
    
    print("\n" + "=" * 60)
    print("LOADING MODELS")
    print("=" * 60)
    
    # Load Zero-DCE enhancer
    print(f"\n  Loading Zero-DCE enhancer...")
    zerodce_model = load_zerodce_model(ZERODCE_WEIGHTS, DEVICE)
    print(f"  ✓ Zero-DCE loaded on {DEVICE.upper()}")
    
    # Load YOLO detector
    print(f"\n  Loading YOLO detector...")
    yolo_model = YOLO(MODEL_PATH)
    print(f"  ✓ YOLO loaded")
    
    print("\n" + "=" * 60)
    print("RUNNING TWO-STAGE INFERENCE")
    print("  Step 1: Enhance with Zero-DCE")
    print("  Step 2: Detect with YOLO")
    print("=" * 60)
    
    # Setup output directories
    output_path = Path(OUTPUT_DIR)
    inference_path = output_path / INFERENCE_DIR
    failures_path = output_path / FAILURES_DIR
    enhanced_path = output_path / ENHANCED_DIR  # NEW: for saving enhanced images
    
    if inference_path.exists():
        shutil.rmtree(inference_path)
    if failures_path.exists():
        shutil.rmtree(failures_path)
    if enhanced_path.exists():
        shutil.rmtree(enhanced_path)
    
    inference_path.mkdir(parents=True, exist_ok=True)
    failures_path.mkdir(parents=True, exist_ok=True)
    enhanced_path.mkdir(parents=True, exist_ok=True)
    
    print(f"\n  Output: {inference_path}")
    print(f"  Enhanced images: {enhanced_path}")
    print(f"  Failures: {failures_path}")
    
    # Get images
    bdd_path = Path(BDD100K_FOLDER)
    images = sorted(list(bdd_path.glob("*.jpg")) + list(bdd_path.glob("*.png")))
    print(f"\n  Processing {len(images)} images...")
    
    # Run inference
    all_detections = []
    failures = []
    class_counts = {}
    
    for i, img_path in enumerate(images):
        if (i + 1) % 10 == 0 or i == 0:
            print(f"    Processing {i+1}/{len(images)}: {img_path.name}")
        
        # STEP 1: Enhance image with Zero-DCE
        enhanced_img = enhance_image_tensor(zerodce_model, img_path, DEVICE)
        
        # Save enhanced image for visualization
        enhanced_file = enhanced_path / img_path.name
        cv2.imwrite(str(enhanced_file), enhanced_img)
        
        # STEP 2: Run YOLO on enhanced image (pass numpy array directly)
        results = yolo_model.predict(
            source=enhanced_img,
            conf=CONFIDENCE_THRESHOLD,
            save=False,
            verbose=False
        )
        
        result = results[0]
        
        # Count detections
        num_detections = len(result.boxes)
        
        # Track class counts
        for box in result.boxes:
            cls_id = int(box.cls[0])
            cls_name = yolo_model.names[cls_id]
            class_counts[cls_name] = class_counts.get(cls_name, 0) + 1
        
        # Identify failures
        is_failure = False
        failure_reason = ""
        
        if num_detections == 0:
            is_failure = True
            failure_reason = "No detections"
        elif num_detections == 1:
            conf = float(result.boxes[0].conf[0])
            if conf < LOW_CONFIDENCE_THRESHOLD:
                is_failure = True
                failure_reason = f"Single uncertain detection (conf: {conf:.2f})"
        
        if is_failure:
            failures.append({
                'path': img_path,
                'reason': failure_reason,
                'num_detections': num_detections
            })
        
        # Save annotated image (from enhanced result)
        annotated = result.plot()
        output_file = inference_path / img_path.name
        cv2.imwrite(str(output_file), annotated)
        
        all_detections.append(num_detections)
    
    return all_detections, failures, class_counts, images, yolo_model


def analyze_failures(failures, failures_path):
    """Save failure samples for report."""
    print("\n" + "=" * 60)
    print("FAILURE ANALYSIS")
    print("=" * 60)
    
    failures_path = Path(failures_path)
    
    samples_to_save = min(MAX_FAILURE_SAMPLES, len(failures))
    print(f"\n  Saving {samples_to_save} failure samples...")
    
    for i, failure in enumerate(failures[:samples_to_save]):
        src = failure['path']
        dst = failures_path / f"failure_{i+1}_{src.name}"
        shutil.copy2(src, dst)
        print(f"    Saved: {dst.name} - {failure['reason']}")
    
    # Write analysis report
    report_path = failures_path / "failure_analysis_zerodce.txt"
    with open(report_path, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("ZERO-DCE TWO-STAGE METHOD FAILURE ANALYSIS\n")
        f.write("Experiment B - with Enhancement on Test Images\n")
        f.write("=" * 60 + "\n\n")
        
        f.write(f"Total failures: {len(failures)}\n\n")
        
        no_detections = sum(1 for f in failures if f['num_detections'] == 0)
        uncertain = len(failures) - no_detections
        
        f.write(f"Breakdown:\n")
        f.write(f"  - No detections: {no_detections}\n")
        f.write(f"  - Uncertain detections: {uncertain}\n\n")
        
        f.write("Detailed failures:\n")
        for i, failure in enumerate(failures):
            f.write(f"  {i+1}. {failure['path'].name}: {failure['reason']}\n")
    
    print(f"\n  Analysis saved to: {report_path}")
    
    return no_detections, uncertain


def print_summary(all_detections, failures, class_counts, no_detections, uncertain):
    """Print inference summary."""
    print("\n" + "=" * 60)
    print("INFERENCE STATISTICS (WITH ZERO-DCE ENHANCEMENT)")
    print("=" * 60)
    
    total_images = len(all_detections)
    total_detections = sum(all_detections)
    avg_detections = total_detections / total_images if total_images > 0 else 0
    
    print(f"\n  Total images processed: {total_images}")
    print(f"  Total detections: {total_detections}")
    print(f"  Average detections per image: {avg_detections:.2f}")
    
    if class_counts:
        print(f"\n  Detections by class:")
        for cls_name, count in sorted(class_counts.items(), key=lambda x: -x[1]):
            print(f"    {cls_name}: {count}")
    
    print(f"\n  Failures: {len(failures)}")
    print(f"    - No detections: {no_detections}")
    print(f"    - Uncertain: {uncertain}")


def main():
    """Main entry point."""
    if not check_requirements():
        print("\n  ✗ Requirements check failed. Exiting.")
        return
    
    # Run inference with enhancement
    all_detections, failures, class_counts, images, model = run_inference()
    
    # Analyze failures
    failures_path = Path(OUTPUT_DIR) / FAILURES_DIR
    no_detections, uncertain = analyze_failures(failures, failures_path)
    
    # Print summary
    print_summary(all_detections, failures, class_counts, no_detections, uncertain)
    
    # Final message
    print("\n" + "=" * 60)
    print("TWO-STAGE GENERALIZATION TEST COMPLETE!")
    print("=" * 60)
    print(f"\n  Results saved to: {OUTPUT_DIR}")
    print(f"    - Annotated images: {INFERENCE_DIR}/")
    print(f"    - Failures: {FAILURES_DIR}/")
    print("\n  Compare with Experiment A (baseline without enhancement)!")
    print("  This test enhanced BDD100K images before YOLO detection.")


if __name__ == "__main__":
    main()
