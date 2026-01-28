"""
Training utilities for the Kiryana Product Classifier.

Provides:
- Training loop with validation
- Phase 1: Frozen backbone training
- Phase 2: Fine-tuning with unfrozen layers
- Early stopping and checkpointing
"""

import os
import argparse
from pathlib import Path
from typing import Optional, Tuple, Dict
from tqdm import tqdm
import sys

# Add project root to path for direct script execution
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from src import config
from src.dataset import get_dataloaders
from src.utils import (
    EarlyStopping, 
    TrainingHistory, 
    save_model, 
    print_model_summary,
    Timer,
    format_time
)
from src.models import BaselineCNN, create_transfer_model


def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device
) -> Tuple[float, float]:
    """
    Train for one epoch.
    
    Returns:
        Tuple of (average_loss, accuracy_percentage)
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc="Training", leave=False)
    
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Statistics
        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{100.0 * correct / total:.2f}%'
        })
    
    epoch_loss = running_loss / total
    epoch_acc = 100.0 * correct / total
    
    return epoch_loss, epoch_acc


def validate(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device
) -> Tuple[float, float]:
    """
    Validate the model.
    
    Returns:
        Tuple of (average_loss, accuracy_percentage)
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="Validating", leave=False):
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    epoch_loss = running_loss / total
    epoch_acc = 100.0 * correct / total
    
    return epoch_loss, epoch_acc


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_epochs: int,
    learning_rate: float,
    model_name: str = "model",
    patience: int = config.PATIENCE
) -> Tuple[nn.Module, TrainingHistory]:
    """
    Full training loop with validation and early stopping.
    
    Args:
        model: PyTorch model to train
        train_loader: Training data loader
        val_loader: Validation data loader
        num_epochs: Maximum number of epochs
        learning_rate: Initial learning rate
        model_name: Name for saving checkpoints
        patience: Early stopping patience
        
    Returns:
        Tuple of (trained_model, training_history)
    """
    device = config.DEVICE
    model = model.to(device)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=learning_rate
    )
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=2
    )
    
    # Training history and early stopping
    history = TrainingHistory()
    early_stopping = EarlyStopping(patience=patience, mode='max')
    
    best_val_acc = 0.0
    best_model_path = config.MODELS_DIR / f"{model_name}_best.pth"
    
    print(f"\n{'='*60}")
    print(f"🚀 Training {model_name}")
    print(f"{'='*60}")
    print(f"Device: {device}")
    print(f"Epochs: {num_epochs}")
    print(f"Learning Rate: {learning_rate}")
    print(f"Batch Size: {train_loader.batch_size}")
    print(f"{'='*60}\n")
    
    timer = Timer()
    timer.start()
    
    for epoch in range(1, num_epochs + 1):
        print(f"\nEpoch {epoch}/{num_epochs}")
        print("-" * 30)
        
        # Train
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        
        # Validate
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        # Update history
        history.update(train_loss, train_acc, val_loss, val_acc)
        
        # Update learning rate
        scheduler.step(val_loss)
        
        # Print epoch results
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_model(
                model, 
                best_model_path,
                optimizer=optimizer,
                epoch=epoch,
                metrics={'val_acc': val_acc, 'val_loss': val_loss}
            )
            print(f"✨ New best model! Val Acc: {val_acc:.2f}%")
        
        # Early stopping check
        if early_stopping(val_acc):
            print(f"\n⚠️  Early stopping triggered after {epoch} epochs")
            break
    
    elapsed = timer.stop()
    print(f"\n{'='*60}")
    print(f"✅ Training complete in {format_time(elapsed)}")
    print(f"📊 Best validation accuracy: {best_val_acc:.2f}%")
    print(f"💾 Best model saved to: {best_model_path}")
    print(f"{'='*60}\n")
    
    # Save training curves
    history.plot(save_path=config.FIGURES_DIR / f"{model_name}_training_curves.png")
    history.save(config.REPORTS_DIR / f"{model_name}_history.json")
    
    return model, history


def train_baseline():
    """Train the baseline CNN model."""
    print("\n" + "="*60)
    print("🏋️ TRAINING BASELINE CNN")
    print("="*60)
    
    # Create data loaders
    train_loader, val_loader, _ = get_dataloaders()
    
    # Create model
    model = BaselineCNN(num_classes=config.NUM_CLASSES)
    print_model_summary(model, "Baseline CNN")
    
    # Train
    model, history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=config.BASELINE_EPOCHS,
        learning_rate=config.BASELINE_LR,
        model_name="baseline_cnn"
    )
    
    return model, history


def train_transfer(model_name: str = config.TRANSFER_MODEL):
    """
    Train transfer learning model with two-phase strategy.
    
    Phase 1: Train only classifier head (backbone frozen)
    Phase 2: Fine-tune top backbone layers
    """
    print("\n" + "="*60)
    print(f"🏋️ TRAINING TRANSFER LEARNING ({model_name.upper()})")
    print("="*60)
    
    # Create data loaders
    train_loader, val_loader, _ = get_dataloaders()
    
    # Create model
    model = create_transfer_model(
        model_name=model_name,
        num_classes=config.NUM_CLASSES,
        pretrained=True
    )
    
    # =====================================
    # PHASE 1: Train classifier only
    # =====================================
    print("\n📌 PHASE 1: Training classifier head (backbone frozen)")
    model.freeze_backbone()
    print_model_summary(model, f"{model_name} (Phase 1)")
    
    model, history1 = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=config.TRANSFER_PHASE1_EPOCHS,
        learning_rate=config.TRANSFER_PHASE1_LR,
        model_name=f"{model_name}_phase1"
    )
    
    # =====================================
    # PHASE 2: Fine-tune top layers
    # =====================================
    print("\n📌 PHASE 2: Fine-tuning top backbone layers")
    model.unfreeze_top_layers()
    print_model_summary(model, f"{model_name} (Phase 2)")
    
    model, history2 = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=config.TRANSFER_PHASE2_EPOCHS,
        learning_rate=config.TRANSFER_PHASE2_LR,
        model_name=f"{model_name}_phase2"
    )
    
    # Save final model
    final_model_path = config.MODELS_DIR / f"{model_name}_final.pth"
    save_model(model, final_model_path)
    
    return model, (history1, history2)


def main():
    """Main training script."""
    parser = argparse.ArgumentParser(description="Train product classifier")
    parser.add_argument(
        "--model", 
        type=str, 
        choices=["baseline", "transfer", "both"],
        default="both",
        help="Which model to train"
    )
    parser.add_argument(
        "--transfer-model",
        type=str,
        choices=["mobilenet_v2", "resnet50", "efficientnet_b0"],
        default=config.TRANSFER_MODEL,
        help="Which pretrained model to use for transfer learning"
    )
    
    args = parser.parse_args()
    
    # Create directories
    config.create_directories()
    
    if args.model in ["baseline", "both"]:
        train_baseline()
    
    if args.model in ["transfer", "both"]:
        train_transfer(model_name=args.transfer_model)
    
    print("\n✅ Training complete!")


if __name__ == "__main__":
    main()
