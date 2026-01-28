"""
Utility functions for the Kiryana Product Classifier.
"""

import os
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report

from src import config


# ============================================================
# TRAINING UTILITIES
# ============================================================

class EarlyStopping:
    """
    Early stopping to stop training when validation loss stops improving.
    
    Args:
        patience: Number of epochs to wait before stopping
        min_delta: Minimum change to qualify as an improvement
        mode: 'min' for loss, 'max' for accuracy
    """
    
    def __init__(self, patience: int = 5, min_delta: float = 0.0, mode: str = 'min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_value = None
        self.early_stop = False
        
    def __call__(self, value: float) -> bool:
        if self.best_value is None:
            self.best_value = value
            return False
        
        if self.mode == 'min':
            improved = value < self.best_value - self.min_delta
        else:
            improved = value > self.best_value + self.min_delta
            
        if improved:
            self.best_value = value
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                
        return self.early_stop


class TrainingHistory:
    """Track training metrics over epochs."""
    
    def __init__(self):
        self.train_loss = []
        self.train_acc = []
        self.val_loss = []
        self.val_acc = []
        
    def update(self, train_loss: float, train_acc: float, 
               val_loss: float, val_acc: float):
        self.train_loss.append(train_loss)
        self.train_acc.append(train_acc)
        self.val_loss.append(val_loss)
        self.val_acc.append(val_acc)
        
    def plot(self, save_path: Optional[Path] = None):
        """Plot training curves."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        epochs = range(1, len(self.train_loss) + 1)
        
        # Loss plot
        axes[0].plot(epochs, self.train_loss, 'b-', label='Train Loss', linewidth=2)
        axes[0].plot(epochs, self.val_loss, 'r-', label='Val Loss', linewidth=2)
        axes[0].set_xlabel('Epoch', fontsize=12)
        axes[0].set_ylabel('Loss', fontsize=12)
        axes[0].set_title('Training & Validation Loss', fontsize=14)
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Accuracy plot
        axes[1].plot(epochs, self.train_acc, 'b-', label='Train Accuracy', linewidth=2)
        axes[1].plot(epochs, self.val_acc, 'r-', label='Val Accuracy', linewidth=2)
        axes[1].set_xlabel('Epoch', fontsize=12)
        axes[1].set_ylabel('Accuracy (%)', fontsize=12)
        axes[1].set_title('Training & Validation Accuracy', fontsize=14)
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"💾 Saved training curves to {save_path}")
        
        plt.show()
        
    def to_dict(self) -> Dict:
        return {
            'train_loss': self.train_loss,
            'train_acc': self.train_acc,
            'val_loss': self.val_loss,
            'val_acc': self.val_acc
        }
    
    def save(self, path: Path):
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)


# ============================================================
# EVALUATION UTILITIES
# ============================================================

def plot_confusion_matrix(
    y_true: List[int],
    y_pred: List[int],
    class_names: List[str],
    save_path: Optional[Path] = None,
    title: str = "Confusion Matrix"
):
    """
    Plot a confusion matrix.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: List of class names
        save_path: Path to save the figure
        title: Plot title
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names
    )
    plt.xlabel('Predicted', fontsize=12)
    plt.ylabel('Actual', fontsize=12)
    plt.title(title, fontsize=14)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"💾 Saved confusion matrix to {save_path}")
    
    plt.show()


def get_classification_report(
    y_true: List[int],
    y_pred: List[int],
    class_names: List[str]
) -> Dict:
    """
    Get classification report as dictionary.
    
    Returns:
        Dictionary with per-class and overall metrics
    """
    report = classification_report(
        y_true, 
        y_pred, 
        target_names=class_names,
        output_dict=True
    )
    return report


def calculate_per_class_accuracy(
    y_true: List[int],
    y_pred: List[int],
    class_names: List[str]
) -> Dict[str, float]:
    """
    Calculate accuracy for each class.
    
    Returns:
        Dictionary mapping class name to accuracy
    """
    cm = confusion_matrix(y_true, y_pred)
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    
    return {
        class_names[i]: float(per_class_acc[i]) * 100
        for i in range(len(class_names))
    }


# ============================================================
# MODEL UTILITIES
# ============================================================

def save_model(
    model: torch.nn.Module,
    path: Path,
    optimizer: Optional[torch.optim.Optimizer] = None,
    epoch: Optional[int] = None,
    metrics: Optional[Dict] = None
):
    """
    Save model checkpoint.
    
    Args:
        model: PyTorch model
        path: Save path
        optimizer: Optional optimizer state
        epoch: Optional current epoch
        metrics: Optional metrics dictionary
    """
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'class_names': config.CLASSES,
        'image_size': config.IMAGE_SIZE
    }
    
    if optimizer:
        checkpoint['optimizer_state_dict'] = optimizer.state_dict()
    if epoch is not None:
        checkpoint['epoch'] = epoch
    if metrics:
        checkpoint['metrics'] = metrics
        
    torch.save(checkpoint, path)
    print(f"💾 Model saved to {path}")


def load_model(model: torch.nn.Module, path: Path) -> torch.nn.Module:
    """
    Load model from checkpoint.
    
    Args:
        model: PyTorch model (architecture must match)
        path: Checkpoint path
        
    Returns:
        Loaded model
    """
    checkpoint = torch.load(path, map_location=config.DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"✅ Model loaded from {path}")
    return model


def count_parameters(model: torch.nn.Module) -> Tuple[int, int]:
    """
    Count model parameters.
    
    Returns:
        Tuple of (total_params, trainable_params)
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def print_model_summary(model: torch.nn.Module, model_name: str = "Model"):
    """Print a summary of the model."""
    total, trainable = count_parameters(model)
    
    print(f"\n{'='*50}")
    print(f"📊 {model_name} Summary")
    print(f"{'='*50}")
    print(f"Total parameters:     {total:,}")
    print(f"Trainable parameters: {trainable:,}")
    print(f"Frozen parameters:    {total - trainable:,}")
    print(f"Device: {config.DEVICE}")
    print(f"{'='*50}\n")


# ============================================================
# PREDICTION UTILITIES
# ============================================================

def predict_image(
    model: torch.nn.Module,
    image_path: str,
    transform=None,
    class_names: Optional[List[str]] = None
) -> Tuple[str, float, Dict[str, float]]:
    """
    Predict class for a single image.
    
    Args:
        model: Trained PyTorch model
        image_path: Path to image file
        transform: Image transform (uses default if None)
        class_names: List of class names
        
    Returns:
        Tuple of (predicted_class, confidence, all_probabilities)
    """
    from PIL import Image
    from .dataset import get_inference_transforms
    
    if transform is None:
        transform = get_inference_transforms()
    
    if class_names is None:
        class_names = config.CLASSES
    
    # Load and transform image
    img = Image.open(image_path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0).to(config.DEVICE)
    
    # Predict
    model.eval()
    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.nn.functional.softmax(outputs, dim=1)
        
    probs = probs.cpu().numpy()[0]
    pred_idx = probs.argmax()
    
    predicted_class = class_names[pred_idx]
    confidence = float(probs[pred_idx]) * 100
    all_probs = {class_names[i]: float(probs[i]) * 100 for i in range(len(class_names))}
    
    return predicted_class, confidence, all_probs


def visualize_prediction(
    model: torch.nn.Module,
    image_path: str,
    class_names: Optional[List[str]] = None
):
    """
    Visualize prediction for a single image.
    """
    from PIL import Image
    from .dataset import get_inference_transforms
    
    predicted_class, confidence, all_probs = predict_image(
        model, image_path, class_names=class_names
    )
    
    # Create visualization
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Show image
    img = Image.open(image_path).convert('RGB')
    axes[0].imshow(img)
    axes[0].set_title(f"Predicted: {predicted_class} ({confidence:.1f}%)", fontsize=14)
    axes[0].axis('off')
    
    # Show probability bar chart
    sorted_probs = dict(sorted(all_probs.items(), key=lambda x: x[1], reverse=True))
    colors = ['green' if k == predicted_class else 'steelblue' for k in sorted_probs.keys()]
    
    axes[1].barh(list(sorted_probs.keys()), list(sorted_probs.values()), color=colors)
    axes[1].set_xlabel('Probability (%)', fontsize=12)
    axes[1].set_title('Class Probabilities', fontsize=14)
    axes[1].set_xlim(0, 100)
    
    plt.tight_layout()
    plt.show()


# ============================================================
# TIMING UTILITIES
# ============================================================

class Timer:
    """Simple timer for measuring execution time."""
    
    def __init__(self):
        self.start_time = None
        
    def start(self):
        self.start_time = time.time()
        
    def stop(self) -> float:
        if self.start_time is None:
            return 0.0
        elapsed = time.time() - self.start_time
        self.start_time = None
        return elapsed
    
    def __enter__(self):
        self.start()
        return self
    
    def __exit__(self, *args):
        elapsed = self.stop()
        print(f"⏱️  Elapsed time: {elapsed:.2f}s")


def format_time(seconds: float) -> str:
    """Format seconds into human-readable string."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        mins = seconds // 60
        secs = seconds % 60
        return f"{int(mins)}m {int(secs)}s"
    else:
        hours = seconds // 3600
        mins = (seconds % 3600) // 60
        return f"{int(hours)}h {int(mins)}m"
