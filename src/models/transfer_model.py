"""
Transfer Learning Models

This module provides transfer learning architectures using pretrained ImageNet models.
Supports: MobileNetV2, ResNet50, EfficientNet-B0

Two-phase training strategy:
1. Phase 1: Freeze backbone, train only classifier head
2. Phase 2: Unfreeze top layers, fine-tune with lower learning rate
"""

import torch
import torch.nn as nn
from torchvision import models
from typing import Literal, Optional

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src import config


ModelType = Literal["mobilenet_v2", "resnet50", "efficientnet_b0"]


class TransferModel(nn.Module):
    """
    Transfer learning model with pretrained backbone.
    
    Args:
        model_name: Name of pretrained model
        num_classes: Number of output classes
        dropout_rate: Dropout probability in classifier
        pretrained: Whether to use pretrained weights
    """
    
    def __init__(
        self,
        model_name: ModelType = "mobilenet_v2",
        num_classes: int = config.NUM_CLASSES,
        dropout_rate: float = config.DROPOUT_RATE,
        pretrained: bool = True
    ):
        super().__init__()
        
        self.model_name = model_name
        self.num_classes = num_classes
        
        # Load pretrained backbone
        if model_name == "mobilenet_v2":
            self.backbone, self.feature_dim = self._create_mobilenet(pretrained)
        elif model_name == "resnet50":
            self.backbone, self.feature_dim = self._create_resnet50(pretrained)
        elif model_name == "efficientnet_b0":
            self.backbone, self.feature_dim = self._create_efficientnet(pretrained)
        else:
            raise ValueError(f"Unknown model: {model_name}")
        
        # Custom classifier head
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(dropout_rate),
            nn.Linear(self.feature_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate / 2),
            nn.Linear(256, num_classes)
        )
        
        # Initialize classifier weights
        self._initialize_classifier()
        
    def _create_mobilenet(self, pretrained: bool):
        """Create MobileNetV2 backbone."""
        weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        mobilenet = models.mobilenet_v2(weights=weights)
        
        # Remove the classifier
        backbone = mobilenet.features
        feature_dim = 1280
        
        return backbone, feature_dim
    
    def _create_resnet50(self, pretrained: bool):
        """Create ResNet50 backbone."""
        weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        resnet = models.resnet50(weights=weights)
        
        # Remove avgpool and fc
        backbone = nn.Sequential(*list(resnet.children())[:-2])
        feature_dim = 2048
        
        return backbone, feature_dim
    
    def _create_efficientnet(self, pretrained: bool):
        """Create EfficientNet-B0 backbone."""
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        effnet = models.efficientnet_b0(weights=weights)
        
        # Remove avgpool and classifier
        backbone = effnet.features
        feature_dim = 1280
        
        return backbone, feature_dim
    
    def _initialize_classifier(self):
        """Initialize classifier weights."""
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # Extract features
        features = self.backbone(x)
        
        # Classify
        output = self.classifier(features)
        
        return output
    
    def freeze_backbone(self):
        """Freeze all backbone layers (Phase 1 training)."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        print(f"❄️  Backbone frozen")
        
    def unfreeze_backbone(self, num_layers: Optional[int] = None):
        """
        Unfreeze backbone layers (Phase 2 training).
        
        Args:
            num_layers: Number of layers to unfreeze from the top.
                       If None, unfreezes all layers.
        """
        if num_layers is None:
            # Unfreeze all
            for param in self.backbone.parameters():
                param.requires_grad = True
            print(f"🔓 Entire backbone unfrozen")
        else:
            # Get all parameters
            params = list(self.backbone.parameters())
            
            # Unfreeze last num_layers
            for param in params[-num_layers:]:
                param.requires_grad = True
            
            print(f"🔓 Last {num_layers} layers unfrozen")
    
    def unfreeze_top_layers(self):
        """Unfreeze approximately the top 1/3 of the backbone for fine-tuning."""
        if self.model_name == "mobilenet_v2":
            # Unfreeze last 4 InvertedResidual blocks
            for layer in self.backbone[-4:]:
                for param in layer.parameters():
                    param.requires_grad = True
                    
        elif self.model_name == "resnet50":
            # Unfreeze layer4 (last residual block)
            for layer in self.backbone[-1:]:
                for param in layer.parameters():
                    param.requires_grad = True
                    
        elif self.model_name == "efficientnet_b0":
            # Unfreeze last 2 blocks
            for layer in self.backbone[-2:]:
                for param in layer.parameters():
                    param.requires_grad = True
        
        print(f"🔓 Top layers of {self.model_name} unfrozen for fine-tuning")
    
    def get_optimizer_params(self, lr_backbone: float, lr_classifier: float):
        """
        Get parameter groups with different learning rates.
        
        Args:
            lr_backbone: Learning rate for backbone (should be lower)
            lr_classifier: Learning rate for classifier (can be higher)
            
        Returns:
            List of parameter groups for optimizer
        """
        return [
            {'params': self.backbone.parameters(), 'lr': lr_backbone},
            {'params': self.classifier.parameters(), 'lr': lr_classifier}
        ]


def create_transfer_model(
    model_name: ModelType = config.TRANSFER_MODEL,
    num_classes: int = config.NUM_CLASSES,
    pretrained: bool = True
) -> TransferModel:
    """
    Factory function to create transfer learning model.
    
    Args:
        model_name: Name of pretrained model
        num_classes: Number of output classes
        pretrained: Whether to use pretrained weights
        
    Returns:
        Transfer learning model
    """
    model = TransferModel(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=pretrained
    )
    
    return model.to(config.DEVICE)


def get_available_models():
    """Return list of available pretrained models."""
    return ["mobilenet_v2", "resnet50", "efficientnet_b0"]


if __name__ == "__main__":
    # Test all models
    print("🧪 Testing Transfer Learning Models...\n")
    
    dummy_input = torch.randn(4, 3, 224, 224).to(config.DEVICE)
    
    for model_name in get_available_models():
        print(f"{'='*50}")
        print(f"Testing {model_name}")
        print(f"{'='*50}")
        
        model = create_transfer_model(model_name=model_name, num_classes=8)
        
        # Test forward pass
        output = model(dummy_input)
        print(f"Input shape:  {dummy_input.shape}")
        print(f"Output shape: {output.shape}")
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        print(f"Total parameters:     {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        
        # Test freeze/unfreeze
        model.freeze_backbone()
        trainable_after_freeze = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"After freeze:         {trainable_after_freeze:,}")
        
        model.unfreeze_top_layers()
        trainable_after_unfreeze = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"After partial unfreeze: {trainable_after_unfreeze:,}")
        
        print()
