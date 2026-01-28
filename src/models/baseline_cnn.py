"""
Baseline CNN Model - Built from Scratch

This module implements a simple CNN architecture for product classification.
It's designed to establish a baseline performance before using transfer learning.

Architecture:
- 3 Convolutional blocks (Conv2D -> BatchNorm -> ReLU -> MaxPool)
- Global Average Pooling
- Fully connected classifier with Dropout
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src import config


class ConvBlock(nn.Module):
    """
    A convolutional block: Conv2D -> BatchNorm -> ReLU -> MaxPool
    """
    
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__()
        
        self.conv = nn.Conv2d(
            in_channels, 
            out_channels, 
            kernel_size=kernel_size, 
            padding=kernel_size // 2
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = F.relu(x)
        x = self.pool(x)
        return x


class BaselineCNN(nn.Module):
    """
    Simple CNN for product classification.
    
    Architecture for 224x224 input:
    - Input: 3 x 224 x 224
    - Block 1: 32 filters -> 32 x 112 x 112
    - Block 2: 64 filters -> 64 x 56 x 56
    - Block 3: 128 filters -> 128 x 28 x 28
    - Block 4: 256 filters -> 256 x 14 x 14
    - Global Average Pooling -> 256
    - FC: 256 -> 128 -> num_classes
    
    Args:
        num_classes: Number of output classes
        dropout_rate: Dropout probability
    """
    
    def __init__(
        self, 
        num_classes: int = config.NUM_CLASSES,
        dropout_rate: float = config.DROPOUT_RATE
    ):
        super().__init__()
        
        # Convolutional blocks
        self.block1 = ConvBlock(3, 32)      # 224 -> 112
        self.block2 = ConvBlock(32, 64)     # 112 -> 56
        self.block3 = ConvBlock(64, 128)    # 56 -> 28
        self.block4 = ConvBlock(128, 256)   # 28 -> 14
        
        # Global Average Pooling
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, num_classes)
        )
        
        # Initialize weights
        self._initialize_weights()
        
    def _initialize_weights(self):
        """Initialize conv and linear layer weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # Feature extraction
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        
        # Global pooling
        x = self.gap(x)
        
        # Classification
        x = self.classifier(x)
        
        return x
    
    def get_features(self, x):
        """Extract features before the classifier (for visualization)."""
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        return x


class BaselineCNNSmall(nn.Module):
    """
    Smaller CNN for smaller datasets or quick experimentation.
    
    Architecture for 224x224 input:
    - Block 1: 16 filters
    - Block 2: 32 filters
    - Block 3: 64 filters
    - FC classifier
    """
    
    def __init__(
        self, 
        num_classes: int = config.NUM_CLASSES,
        dropout_rate: float = 0.3
    ):
        super().__init__()
        
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            # Block 2
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            # Block 3
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(32, num_classes)
        )
        
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def create_baseline_model(
    num_classes: int = config.NUM_CLASSES,
    small: bool = False
) -> nn.Module:
    """
    Factory function to create baseline model.
    
    Args:
        num_classes: Number of output classes
        small: Whether to use smaller model variant
        
    Returns:
        Baseline CNN model
    """
    if small:
        model = BaselineCNNSmall(num_classes=num_classes)
    else:
        model = BaselineCNN(num_classes=num_classes)
    
    return model.to(config.DEVICE)


if __name__ == "__main__":
    # Test the model
    print("🧪 Testing Baseline CNN...")
    
    model = BaselineCNN(num_classes=8)
    model.to(config.DEVICE)
    
    # Test forward pass
    dummy_input = torch.randn(4, 3, 224, 224).to(config.DEVICE)
    output = model(dummy_input)
    
    print(f"Input shape:  {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\nTotal parameters:     {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Test small model
    print("\n🧪 Testing Small Baseline CNN...")
    small_model = BaselineCNNSmall(num_classes=8)
    small_model.to(config.DEVICE)
    
    output = small_model(dummy_input)
    print(f"Output shape: {output.shape}")
    
    small_params = sum(p.numel() for p in small_model.parameters())
    print(f"Total parameters: {small_params:,}")
