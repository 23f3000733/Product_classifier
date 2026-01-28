"""
Dataset utilities for loading and transforming product images.

This module provides:
- Custom PyTorch Dataset class
- Data augmentation transforms
- Train/Val/Test data loaders
"""

import os
import random
import shutil
from pathlib import Path
from typing import Tuple, Dict, List

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from PIL import Image
import matplotlib.pyplot as plt

from src import config


# ============================================================
# DATA TRANSFORMS
# ============================================================

def get_train_transforms():
    """
    Get training data transforms with augmentation.
    
    Augmentations applied:
    - Random horizontal flip
    - Random rotation (±15 degrees)
    - Color jitter (brightness, contrast, saturation)
    - Random resized crop
    - Normalization
    """
    return transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE + 32, config.IMAGE_SIZE + 32)),
        transforms.RandomResizedCrop(config.IMAGE_SIZE, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
            hue=0.1
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD)
    ])


def get_val_transforms():
    """
    Get validation/test data transforms (no augmentation).
    
    Only applies:
    - Resize
    - Center crop
    - Normalization
    """
    return transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE + 32, config.IMAGE_SIZE + 32)),
        transforms.CenterCrop(config.IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD)
    ])


def get_inference_transforms():
    """
    Get transforms for inference/prediction.
    Same as validation but returns tensor ready for model.
    """
    return get_val_transforms()


# ============================================================
# DATA SPLITTING
# ============================================================

def split_dataset(
    source_dir: Path = config.RAW_DATA_DIR,
    train_dir: Path = config.TRAIN_DIR,
    val_dir: Path = config.VAL_DIR,
    test_dir: Path = config.TEST_DIR,
    train_ratio: float = config.TRAIN_RATIO,
    val_ratio: float = config.VAL_RATIO,
    seed: int = config.RANDOM_SEED
):
    """
    Split raw data into train/val/test sets.
    
    Args:
        source_dir: Directory containing class folders with images
        train_dir: Output directory for training data
        val_dir: Output directory for validation data
        test_dir: Output directory for test data
        train_ratio: Fraction of data for training
        val_ratio: Fraction of data for validation
        seed: Random seed for reproducibility
    """
    random.seed(seed)
    
    # Get all class directories
    class_dirs = [d for d in source_dir.iterdir() if d.is_dir()]
    
    if not class_dirs:
        raise ValueError(f"No class directories found in {source_dir}")
    
    print(f"📂 Found {len(class_dirs)} classes: {[d.name for d in class_dirs]}")
    
    stats = {"train": 0, "val": 0, "test": 0}
    
    for class_dir in class_dirs:
        class_name = class_dir.name
        
        # Get all image files
        images = list(class_dir.glob("*.jpg")) + \
                 list(class_dir.glob("*.jpeg")) + \
                 list(class_dir.glob("*.png"))
        
        if not images:
            print(f"  ⚠️  No images found in {class_name}")
            continue
        
        # Shuffle images
        random.shuffle(images)
        
        # Calculate split indices
        n_total = len(images)
        
        # For small datasets, ensure at least 1 image per split
        if n_total >= 3:
            # Ensure at least 1 for val and 1 for test
            n_val = max(1, int(n_total * val_ratio))
            n_test = max(1, int(n_total * (1 - train_ratio - val_ratio)))
            n_train = n_total - n_val - n_test
            
            # Make sure train has at least 1
            if n_train < 1:
                n_train = 1
                n_val = max(1, (n_total - 1) // 2)
                n_test = n_total - n_train - n_val
        elif n_total == 2:
            # With only 2 images: 1 train, 0 val, 1 test
            n_train, n_val, n_test = 1, 0, 1
        else:
            # With only 1 image: put in train
            n_train, n_val, n_test = 1, 0, 0
        
        train_images = images[:n_train]
        val_images = images[n_train:n_train + n_val]
        test_images = images[n_train + n_val:]
        
        # Create class directories in train/val/test
        for split_dir, split_images, split_name in [
            (train_dir, train_images, "train"),
            (val_dir, val_images, "val"),
            (test_dir, test_images, "test")
        ]:
            class_split_dir = split_dir / class_name
            class_split_dir.mkdir(parents=True, exist_ok=True)
            
            for img_path in split_images:
                dest_path = class_split_dir / img_path.name
                shutil.copy2(img_path, dest_path)
                stats[split_name] += 1
        
        print(f"  ✅ {class_name}: {len(train_images)} train, "
              f"{len(val_images)} val, {len(test_images)} test")
    
    print(f"\n📊 Total: {stats['train']} train, {stats['val']} val, {stats['test']} test")
    return stats


# ============================================================
# DATA LOADERS
# ============================================================

def get_dataloaders() -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation and test data loaders.
    
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    # Create datasets using ImageFolder
    train_dataset = datasets.ImageFolder(
        root=config.TRAIN_DIR,
        transform=get_train_transforms()
    )
    
    val_dataset = datasets.ImageFolder(
        root=config.VAL_DIR,
        transform=get_val_transforms()
    )
    
    test_dataset = datasets.ImageFolder(
        root=config.TEST_DIR,
        transform=get_val_transforms()
    )
    
    # Print dataset info
    print(f"📊 Dataset sizes:")
    print(f"   Train: {len(train_dataset)}")
    print(f"   Val:   {len(val_dataset)}")
    print(f"   Test:  {len(test_dataset)}")
    print(f"   Classes: {train_dataset.classes}")
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.VAL_BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.VAL_BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader


def get_class_names() -> List[str]:
    """Get class names from the training dataset."""
    if config.TRAIN_DIR.exists():
        train_dataset = datasets.ImageFolder(root=config.TRAIN_DIR)
        return train_dataset.classes
    return config.CLASSES


# ============================================================
# VISUALIZATION
# ============================================================

def visualize_augmentations(image_path: str, num_samples: int = 6):
    """
    Visualize data augmentation effects on a single image.
    
    Args:
        image_path: Path to an image file
        num_samples: Number of augmented versions to show
    """
    img = Image.open(image_path).convert('RGB')
    transform = get_train_transforms()
    
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    axes = axes.flatten()
    
    # Show original
    axes[0].imshow(img)
    axes[0].set_title("Original")
    axes[0].axis('off')
    
    # Show augmented versions
    for i in range(1, min(num_samples, 6)):
        # Apply transform and denormalize for display
        augmented = transform(img)
        
        # Denormalize
        mean = torch.tensor(config.IMAGENET_MEAN).view(3, 1, 1)
        std = torch.tensor(config.IMAGENET_STD).view(3, 1, 1)
        display_img = augmented * std + mean
        display_img = display_img.permute(1, 2, 0).numpy()
        display_img = display_img.clip(0, 1)
        
        axes[i].imshow(display_img)
        axes[i].set_title(f"Augmented {i}")
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "augmentation_examples.png", dpi=150)
    plt.show()
    print(f"💾 Saved to {config.FIGURES_DIR / 'augmentation_examples.png'}")


def visualize_batch(loader: DataLoader, num_images: int = 16):
    """
    Visualize a batch of images from a data loader.
    
    Args:
        loader: PyTorch DataLoader
        num_images: Number of images to display
    """
    # Get one batch
    images, labels = next(iter(loader))
    
    # Get class names
    class_names = get_class_names()
    
    # Create grid
    nrows = int(num_images ** 0.5)
    ncols = int(num_images / nrows)
    
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 12))
    axes = axes.flatten()
    
    # Denormalize for display
    mean = torch.tensor(config.IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(config.IMAGENET_STD).view(3, 1, 1)
    
    for i in range(min(num_images, len(images))):
        img = images[i] * std + mean
        img = img.permute(1, 2, 0).numpy()
        img = img.clip(0, 1)
        
        axes[i].imshow(img)
        axes[i].set_title(class_names[labels[i]])
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "batch_visualization.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    # Test the module
    print("🧪 Testing dataset module...")
    
    # Check if raw data exists
    if config.RAW_DATA_DIR.exists():
        class_dirs = list(config.RAW_DATA_DIR.iterdir())
        print(f"Found {len(class_dirs)} class directories in raw data")
        
        # Count images per class
        for d in class_dirs:
            if d.is_dir():
                images = list(d.glob("*.jpg")) + list(d.glob("*.png"))
                print(f"  {d.name}: {len(images)} images")
    else:
        print(f"⚠️  Raw data directory not found: {config.RAW_DATA_DIR}")
        print("   Please add your images first!")
