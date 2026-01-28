"""
Configuration settings for the Kiryana Product Classifier
"""

import os
from pathlib import Path

# ============================================================
# PATH CONFIGURATION
# ============================================================

# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent.absolute()

# Data directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
TRAIN_DIR = PROCESSED_DATA_DIR / "train"
VAL_DIR = PROCESSED_DATA_DIR / "val"
TEST_DIR = PROCESSED_DATA_DIR / "test"

# Model save directory
MODELS_DIR = PROJECT_ROOT / "models"

# Reports directory
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# ============================================================
# CLASS CONFIGURATION
# ============================================================

# Define your product categories here
CLASSES = [
    "rice",
    "atta",
    "dal",
    "oil",
    "biscuits",
    "snacks",
    "cold_drinks",
    "masala"
]

NUM_CLASSES = len(CLASSES)

# ============================================================
# IMAGE CONFIGURATION
# ============================================================

# Target image size for training
IMAGE_SIZE = 224  # 224x224 pixels (standard for most pretrained models)

# Normalization values (ImageNet statistics)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# ============================================================
# DATASET CONFIGURATION
# ============================================================

# Train/Val/Test split ratios
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Random seed for reproducibility
RANDOM_SEED = 42

# ============================================================
# TRAINING CONFIGURATION
# ============================================================

# Batch sizes
BATCH_SIZE = 32
VAL_BATCH_SIZE = 32

# Number of data loading workers
NUM_WORKERS = 0  # Set to 0 for Windows compatibility, 2-4 for Linux

# Training epochs
BASELINE_EPOCHS = 30
TRANSFER_PHASE1_EPOCHS = 10  # Freeze backbone
TRANSFER_PHASE2_EPOCHS = 10  # Fine-tune backbone

# Learning rates
BASELINE_LR = 1e-3
TRANSFER_PHASE1_LR = 1e-3
TRANSFER_PHASE2_LR = 1e-4

# Early stopping patience
PATIENCE = 5

# ============================================================
# MODEL CONFIGURATION
# ============================================================

# Pretrained model for transfer learning
TRANSFER_MODEL = "mobilenet_v2"  # Options: "mobilenet_v2", "resnet50", "efficientnet_b0"

# Dropout rate
DROPOUT_RATE = 0.5

# ============================================================
# DEVICE CONFIGURATION
# ============================================================

import torch
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def create_directories():
    """Create all necessary directories if they don't exist."""
    directories = [
        RAW_DATA_DIR,
        TRAIN_DIR,
        VAL_DIR,
        TEST_DIR,
        MODELS_DIR,
        FIGURES_DIR,
    ]
    
    # Create class subdirectories in raw data
    for class_name in CLASSES:
        directories.append(RAW_DATA_DIR / class_name)
    
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
        
    print(f"✅ Created {len(directories)} directories")

def get_class_to_idx():
    """Return class name to index mapping."""
    return {cls: idx for idx, cls in enumerate(CLASSES)}

def get_idx_to_class():
    """Return index to class name mapping."""
    return {idx: cls for idx, cls in enumerate(CLASSES)}


if __name__ == "__main__":
    print("📁 Project Configuration")
    print(f"   Project Root: {PROJECT_ROOT}")
    print(f"   Device: {DEVICE}")
    print(f"   Classes ({NUM_CLASSES}): {CLASSES}")
    print(f"   Image Size: {IMAGE_SIZE}x{IMAGE_SIZE}")
    
    create_directories()
