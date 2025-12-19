
import os
import shutil
import torch
import torch.nn as nn
import torchvision
from pathlib import Path
from PIL import Image
import numpy as np
from tqdm import tqdm

# =============================================================================
# CONFIGURATION - UPDATE THESE PATHS
# =============================================================================

# Path to the original YOLO-formatted ExDark dataset (from 1_prepare_exdark.py)
INPUT_DATASET = r"c:\Users\shehe\Documents\Projects\DEM-YOLO\exdark_yolo"

# Path to save Zero-DCE enhanced dataset
OUTPUT_DATASET = r"c:\Users\shehe\Documents\Projects\DEM-YOLO\exdark_zerodce"

# Path to Zero-DCE pretrained weights
ZERODCE_WEIGHTS = r"c:\Users\shehe\Documents\Projects\DEM-YOLO\Zero-DCE\Snapshots\Epoch99.pth"

# Image size for Zero-DCE processing (resize to prevent OOM on RTX 3050)
# Images are resized to this size before enhancement, then resized back to original
RESIZE_FOR_ENHANCEMENT = (512, 512)  # Safe for 8GB VRAM


# Device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# =============================================================================
# ZERO-DCE MODEL ARCHITECTURE
# =============================================================================

class enhance_net_nopool(nn.Module):
    """
    Zero-DCE (Zero-Reference Deep Curve Estimation) Network
    
    Reference: "Zero-Reference Deep Curve Estimation for Low-Light Image Enhancement"
    https://arxiv.org/abs/2001.06826
    
    This network learns to estimate pixel-wise curve parameters that can
    enhance low-light images without requiring paired training data.
    """
    
    def __init__(self):
        super(enhance_net_nopool, self).__init__()
        
        # Number of iterations for the enhancement curve
        self.relu = nn.ReLU(inplace=True)
        
        # Feature extraction layers (7 conv layers)
        number_f = 32  # Number of filters
        
        self.e_conv1 = nn.Conv2d(3, number_f, 3, 1, 1, bias=True)
        self.e_conv2 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv3 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv4 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv5 = nn.Conv2d(number_f * 2, number_f, 3, 1, 1, bias=True)
        self.e_conv6 = nn.Conv2d(number_f * 2, number_f, 3, 1, 1, bias=True)
        self.e_conv7 = nn.Conv2d(number_f * 2, 24, 3, 1, 1, bias=True)  # 24 = 3 channels * 8 iterations
        
        # Max pooling is NOT used (hence "nopool")
        
    def forward(self, x):
        """
        Forward pass through the network.
        
        Args:
            x: Input image tensor [B, 3, H, W] in range [0, 1]
            
        Returns:
            x_r: Curve parameter maps
            enhance_image: Enhanced image
            x: Original input (for loss calculation)
        """
        # Feature extraction with skip connections
        x1 = self.relu(self.e_conv1(x))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3))
        
        # Decoder with skip connections
        x5 = self.relu(self.e_conv5(torch.cat([x3, x4], 1)))
        x6 = self.relu(self.e_conv6(torch.cat([x2, x5], 1)))
        
        # Output: 24 curve parameter maps (8 iterations * 3 channels)
        x_r = torch.tanh(self.e_conv7(torch.cat([x1, x6], 1)))
        
        # Split into 8 iterations (each with 3 channels for RGB)
        r1, r2, r3, r4, r5, r6, r7, r8 = torch.split(x_r, 3, dim=1)
        
        # Apply enhancement curve iteratively
        # Formula: enhanced = img + curve * img * (1 - img)
        enhance_image = x + r1 * (torch.pow(x, 2) - x)
        enhance_image = enhance_image + r2 * (torch.pow(enhance_image, 2) - enhance_image)
        enhance_image = enhance_image + r3 * (torch.pow(enhance_image, 2) - enhance_image)
        enhance_image = enhance_image + r4 * (torch.pow(enhance_image, 2) - enhance_image)
        enhance_image = enhance_image + r5 * (torch.pow(enhance_image, 2) - enhance_image)
        enhance_image = enhance_image + r6 * (torch.pow(enhance_image, 2) - enhance_image)
        enhance_image = enhance_image + r7 * (torch.pow(enhance_image, 2) - enhance_image)
        enhance_image = enhance_image + r8 * (torch.pow(enhance_image, 2) - enhance_image)
        
        # Clamp to valid range
        enhance_image = torch.clamp(enhance_image, 0, 1)
        
        return x_r, enhance_image, x


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def load_zerodce_model(weights_path: str, device: str) -> enhance_net_nopool:
    """Load Zero-DCE model with pretrained weights."""
    print(f"  Loading Zero-DCE model from: {weights_path}")
    
    model = enhance_net_nopool()
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model = model.to(device)
    model.eval()
    
    print(f"  ✓ Model loaded successfully on {device.upper()}")
    return model


def enhance_image(model: enhance_net_nopool, image_path: Path, device: str) -> np.ndarray:
    """
    Enhance a single image using Zero-DCE.
    
    Args:
        model: Loaded Zero-DCE model
        image_path: Path to input image
        device: CUDA or CPU
        
    Returns:
        Enhanced image as numpy array (H, W, 3) in range [0, 255]
    """
    # Load image
    img = Image.open(image_path).convert('RGB')
    original_size = img.size  # (W, H)
    
    # Resize if specified
    if RESIZE_FOR_ENHANCEMENT is not None:
        img = img.resize(RESIZE_FOR_ENHANCEMENT, Image.BILINEAR)
    
    # Convert to tensor
    img_np = np.asarray(img) / 255.0
    img_tensor = torch.from_numpy(img_np).float()
    img_tensor = img_tensor.permute(2, 0, 1)  # HWC -> CHW
    img_tensor = img_tensor.unsqueeze(0).to(device)  # Add batch dim
    
    # Enhance
    with torch.no_grad():
        _, enhanced, _ = model(img_tensor)
    
    # Convert back to numpy
    enhanced_np = enhanced.squeeze(0).permute(1, 2, 0).cpu().numpy()  # CHW -> HWC
    enhanced_np = (enhanced_np * 255).astype(np.uint8)
    
    # Resize back to original size if we resized
    if RESIZE_FOR_ENHANCEMENT is not None:
        enhanced_img = Image.fromarray(enhanced_np)
        enhanced_img = enhanced_img.resize(original_size, Image.BILINEAR)
        enhanced_np = np.asarray(enhanced_img)
    
    return enhanced_np


def process_dataset(model: enhance_net_nopool, input_dir: Path, output_dir: Path, device: str):
    """
    Process entire dataset: enhance images and copy labels.
    """
    splits = ['train', 'val', 'test']
    
    for split in splits:
        split_input = input_dir / split
        split_output = output_dir / split
        
        if not split_input.exists():
            print(f"  Warning: {split} split not found, skipping...")
            continue
        
        print(f"\n  Processing {split} split...")
        
        # Create output directories
        images_input = split_input / 'images'
        images_output = split_output / 'images'
        labels_input = split_input / 'labels'
        labels_output = split_output / 'labels'
        
        images_output.mkdir(parents=True, exist_ok=True)
        labels_output.mkdir(parents=True, exist_ok=True)
        
        # Copy labels (no changes needed)
        if labels_input.exists():
            print(f"    Copying labels...")
            for label_file in labels_input.iterdir():
                if label_file.suffix == '.txt':
                    shutil.copy2(label_file, labels_output / label_file.name)
        
        # Enhance images
        if images_input.exists():
            image_files = [f for f in images_input.iterdir() 
                          if f.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp'}]
            
            print(f"    Enhancing {len(image_files)} images...")
            
            for img_path in tqdm(image_files, desc=f"    {split}"):
                try:
                    # Enhance image
                    enhanced = enhance_image(model, img_path, device)
                    
                    # Save enhanced image (as JPEG for efficiency)
                    output_path = images_output / img_path.name
                    enhanced_pil = Image.fromarray(enhanced)
                    enhanced_pil.save(output_path, quality=95)
                    
                except Exception as e:
                    print(f"      Warning: Failed to process {img_path.name}: {e}")
                    # Copy original as fallback
                    shutil.copy2(img_path, images_output / img_path.name)


def create_yaml_config(output_dir: Path):
    """Create YOLO dataset configuration YAML file."""
    yaml_content = f"""# ExDark + Zero-DCE Enhanced Dataset Configuration
# Auto-generated by 4_preprocess_zerodce.py
# Author: Rana Sikander (Two-Stage Method Lead - Experiment B)

# ABSOLUTE paths
path: {output_dir.as_posix()}
train: {(output_dir / 'train' / 'images').as_posix()}
val: {(output_dir / 'val' / 'images').as_posix()}
test: {(output_dir / 'test' / 'images').as_posix()}

# Number of classes
nc: 12

# Class names (same as original ExDark)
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
    
    yaml_path = output_dir / "exdark_zerodce.yaml"
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)
    
    print(f"\n  YAML config saved to: {yaml_path}")
    
    # Also save to project root for easy access
    project_yaml = output_dir.parent / "exdark_zerodce.yaml"
    with open(project_yaml, 'w') as f:
        f.write(yaml_content)
    print(f"  YAML config also saved to: {project_yaml}")
    
    return yaml_path


def main():
    """Main execution function."""
    print("=" * 60)
    print("Zero-DCE Image Enhancement for YOLOv8")
    print("Author: Rana Sikander (Two-Stage Method Lead - Experiment B)")
    print("=" * 60)
    
    # Check paths
    print("\n" + "=" * 60)
    print("PATH VALIDATION")
    print("=" * 60)
    
    input_path = Path(INPUT_DATASET)
    output_path = Path(OUTPUT_DATASET)
    weights_path = Path(ZERODCE_WEIGHTS)
    
    if not input_path.exists():
        print(f"\n  ✗ Input dataset not found: {input_path}")
        print("  Run 1_prepare_exdark.py first!")
        return
    else:
        print(f"\n  ✓ Input dataset: {input_path}")
    
    if not weights_path.exists():
        print(f"\n  ✗ Zero-DCE weights not found: {weights_path}")
        print("  Please ensure Zero-DCE weights are downloaded!")
        return
    else:
        print(f"  ✓ Zero-DCE weights: {weights_path}")
    
    print(f"  → Output dataset: {output_path}")
    print(f"  → Device: {DEVICE}")
    
    # Check CUDA
    print("\n" + "=" * 60)
    print("HARDWARE CHECK")
    print("=" * 60)
    
    if torch.cuda.is_available():
        print(f"\n  ✓ CUDA Available: {torch.cuda.get_device_name(0)}")
    else:
        print("\n  ⚠ CUDA not available, using CPU (slower)")
    
    # Clean output directory if exists
    if output_path.exists():
        print(f"\n  Cleaning existing output directory...")
        shutil.rmtree(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Load model
    print("\n" + "=" * 60)
    print("LOADING ZERO-DCE MODEL")
    print("=" * 60)
    
    model = load_zerodce_model(str(weights_path), DEVICE)
    
    # Process dataset
    print("\n" + "=" * 60)
    print("ENHANCING IMAGES WITH ZERO-DCE")
    print("=" * 60)
    
    process_dataset(model, input_path, output_path, DEVICE)
    
    # Create YAML config
    print("\n" + "=" * 60)
    print("CREATING YAML CONFIGURATION")
    print("=" * 60)
    
    create_yaml_config(output_path)
    
    # Done
    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETE!")
    print("=" * 60)
    print(f"\n  Enhanced dataset saved to: {output_path}")
    print(f"  YAML config ready: exdark_zerodce.yaml")
    print("\n  Next step for Rana Sikander: Train YOLO on enhanced data!")
    print("  Command: python -c \"from ultralytics import YOLO; YOLO('yolov8n.pt').train(data='exdark_zerodce.yaml', epochs=50)\"")


if __name__ == "__main__":
    main()
