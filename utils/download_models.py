"""
ViolationAI — Model Weight Downloader
Run this script to download pretrained base weights before fine-tuning.
"""
import os
import sys
import urllib.request
from pathlib import Path

MODELS_DIR = Path(__file__).parent.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)


def download(url: str, dest: Path, label: str):
    if dest.exists():
        print(f"  ✓ {label} already exists — skipping")
        return
    print(f"  ↓ Downloading {label}...")
    try:
        urllib.request.urlretrieve(url, dest)
        print(f"  ✓ {label} saved to {dest}")
    except Exception as e:
        print(f"  ✗ Failed to download {label}: {e}")
        print(f"    Please download manually from the URL above.")


def main():
    print("ViolationAI — Model Weight Downloader")
    print("=" * 50)

    # YOLOv8x base weights (fine-tune on IDD yourself)
    download(
        "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8x.pt",
        MODELS_DIR / "yolov8x_idd.pt",
        "YOLOv8x base weights (rename/fine-tune for IDD)"
    )

    print()
    print("Note: The following weights require fine-tuning on your datasets.")
    print("  - helmet_classifier.pt   → Fine-tune on Roboflow Helmet Detection v3")
    print("  - lane_segmentation.pt   → Fine-tune on CULane dataset")
    print("  - wpod_net.h5            → Download from github.com/sergiomsilva/alpr-unconstrained")
    print("  - violation_classifier.pt→ Train ResNet-50 multi-label on annotated data")
    print("  - traffic_light.pt       → Fine-tune on LISA Traffic Light Dataset")
    print()
    print("For demo mode (no weights needed):")
    print("  python demo/run_demo.py")
    print()
    print("See models/README.md for detailed instructions.")


if __name__ == "__main__":
    main()
