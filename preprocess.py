"""
Data Preprocessing Script

Run this script after collecting raw images to:
1. Split data into train/val/test sets
2. Visualize augmentation examples
3. Show dataset statistics
"""

import sys
from pathlib import Path

# Use non-interactive backend for CLI
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src import config
from src.dataset import split_dataset, get_dataloaders


def main():
    print("="*60)
    print("🔧 DATA PREPROCESSING")
    print("="*60)
    
    # Create directories
    config.create_directories()
    
    # Check for raw data
    raw_classes = list(config.RAW_DATA_DIR.iterdir())
    raw_classes = [d for d in raw_classes if d.is_dir()]
    
    if not raw_classes:
        print(f"\n⚠️  No data found in {config.RAW_DATA_DIR}")
        print("Please add your images to the following folders:")
        for cls in config.CLASSES:
            print(f"  - {config.RAW_DATA_DIR / cls}/")
        return
    
    # Show raw data statistics
    print("\n📊 Raw Data Statistics:")
    print("-" * 40)
    total_images = 0
    for class_dir in sorted(raw_classes):
        images = list(class_dir.glob("*.jpg")) + \
                 list(class_dir.glob("*.jpeg")) + \
                 list(class_dir.glob("*.png"))
        print(f"  {class_dir.name}: {len(images)} images")
        total_images += len(images)
    print(f"  {'Total':}: {total_images} images")
    
    # Split the dataset
    print("\n📂 Splitting dataset...")
    split_dataset()
    
    # Test loading
    print("\n🔄 Testing data loaders...")
    try:
        train_loader, val_loader, test_loader = get_dataloaders()
        
        print("\n✅ Preprocessing complete!")
        print(f"   Train: {len(train_loader.dataset)} images")
        print(f"   Val:   {len(val_loader.dataset)} images")
        print(f"   Test:  {len(test_loader.dataset)} images")
        print(f"\n💡 Tip: Use the Jupyter notebooks for interactive visualization.")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("Make sure you have images in the correct folders.")


if __name__ == "__main__":
    main()

