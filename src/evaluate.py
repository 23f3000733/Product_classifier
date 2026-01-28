"""
Model Evaluation Script

Provides comprehensive evaluation including:
- Test set accuracy
- Per-class accuracy
- Confusion matrix
- Classification report
- Sample predictions visualization
"""

import argparse
from pathlib import Path
from typing import List, Dict, Tuple
import json
import sys

# Add project root to path for direct script execution
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np

from src import config
from src.dataset import get_dataloaders, get_class_names
from src.utils import (
    load_model,
    plot_confusion_matrix,
    get_classification_report,
    calculate_per_class_accuracy,
    visualize_prediction,
    Timer
)
from src.models import BaselineCNN, create_transfer_model


def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
    class_names: List[str],
    model_name: str = "model"
) -> Dict:
    """
    Comprehensive model evaluation.
    
    Args:
        model: Trained PyTorch model
        test_loader: Test data loader
        class_names: List of class names
        model_name: Name for saving results
        
    Returns:
        Dictionary with evaluation metrics
    """
    device = config.DEVICE
    model = model.to(device)
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    print(f"\n{'='*60}")
    print(f"📊 Evaluating {model_name}")
    print(f"{'='*60}")
    
    timer = Timer()
    timer.start()
    
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Evaluating"):
            images = images.to(device)
            
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, preds = outputs.max(1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())
    
    elapsed = timer.stop()
    
    # Calculate metrics
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    overall_accuracy = (all_preds == all_labels).mean() * 100
    
    # Per-class accuracy
    per_class_acc = calculate_per_class_accuracy(all_labels, all_preds, class_names)
    
    # Classification report
    class_report = get_classification_report(all_labels, all_preds, class_names)
    
    # Print results
    print(f"\n{'='*40}")
    print(f"📈 RESULTS: {model_name}")
    print(f"{'='*40}")
    print(f"Overall Test Accuracy: {overall_accuracy:.2f}%")
    print(f"Inference Time: {elapsed:.2f}s ({len(all_labels)/elapsed:.1f} images/sec)")
    print(f"\nPer-Class Accuracy:")
    for class_name, acc in per_class_acc.items():
        bar = "█" * int(acc / 5) + "░" * (20 - int(acc / 5))
        print(f"  {class_name:15s}: {bar} {acc:.1f}%")
    
    # Plot confusion matrix
    plot_confusion_matrix(
        all_labels,
        all_preds,
        class_names,
        save_path=config.FIGURES_DIR / f"{model_name}_confusion_matrix.png",
        title=f"Confusion Matrix - {model_name}"
    )
    
    # Compile results
    results = {
        "model_name": model_name,
        "overall_accuracy": float(overall_accuracy),
        "per_class_accuracy": per_class_acc,
        "classification_report": class_report,
        "num_test_samples": len(all_labels),
        "inference_time_seconds": elapsed,
        "images_per_second": len(all_labels) / elapsed
    }
    
    # Save results
    results_path = config.REPORTS_DIR / f"{model_name}_results.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n💾 Results saved to {results_path}")
    
    return results


def visualize_predictions(
    model: nn.Module,
    test_loader: DataLoader,
    class_names: List[str],
    num_samples: int = 9,
    model_name: str = "model"
):
    """
    Visualize sample predictions from the model.
    """
    device = config.DEVICE
    model = model.to(device)
    model.eval()
    
    # Get one batch
    images, labels = next(iter(test_loader))
    images = images[:num_samples]
    labels = labels[:num_samples]
    
    with torch.no_grad():
        outputs = model(images.to(device))
        probs = torch.softmax(outputs, dim=1)
        _, preds = outputs.max(1)
    
    preds = preds.cpu()
    probs = probs.cpu()
    
    # Denormalize images for display
    mean = torch.tensor(config.IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(config.IMAGENET_STD).view(3, 1, 1)
    
    # Create grid
    nrows = int(np.ceil(np.sqrt(num_samples)))
    ncols = nrows
    
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 12))
    axes = axes.flatten()
    
    for i in range(num_samples):
        img = images[i] * std + mean
        img = img.permute(1, 2, 0).numpy()
        img = img.clip(0, 1)
        
        true_label = class_names[labels[i]]
        pred_label = class_names[preds[i]]
        confidence = probs[i][preds[i]].item() * 100
        
        # Color based on correct/incorrect
        color = 'green' if preds[i] == labels[i] else 'red'
        
        axes[i].imshow(img)
        axes[i].set_title(
            f"True: {true_label}\nPred: {pred_label} ({confidence:.1f}%)",
            color=color,
            fontsize=9
        )
        axes[i].axis('off')
    
    # Hide empty subplots
    for i in range(num_samples, len(axes)):
        axes[i].axis('off')
    
    plt.suptitle(f"Sample Predictions - {model_name}", fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    save_path = config.FIGURES_DIR / f"{model_name}_predictions.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"💾 Saved predictions to {save_path}")
    plt.show()


def find_misclassified(
    model: nn.Module,
    test_loader: DataLoader,
    class_names: List[str],
    num_samples: int = 16,
    model_name: str = "model"
):
    """
    Find and visualize misclassified images for error analysis.
    """
    device = config.DEVICE
    model = model.to(device)
    model.eval()
    
    misclassified_images = []
    misclassified_labels = []
    misclassified_preds = []
    misclassified_probs = []
    
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images.to(device))
            probs = torch.softmax(outputs, dim=1)
            _, preds = outputs.max(1)
            
            # Find misclassified
            mask = preds.cpu() != labels
            
            for i in torch.where(mask)[0]:
                if len(misclassified_images) < num_samples:
                    misclassified_images.append(images[i])
                    misclassified_labels.append(labels[i].item())
                    misclassified_preds.append(preds[i].cpu().item())
                    misclassified_probs.append(probs[i].cpu())
            
            if len(misclassified_images) >= num_samples:
                break
    
    if not misclassified_images:
        print("🎉 No misclassified samples found!")
        return
    
    # Visualize
    mean = torch.tensor(config.IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(config.IMAGENET_STD).view(3, 1, 1)
    
    nrows = int(np.ceil(np.sqrt(len(misclassified_images))))
    ncols = nrows
    
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 14))
    axes = axes.flatten()
    
    for i, (img, true_idx, pred_idx, probs) in enumerate(
        zip(misclassified_images, misclassified_labels, 
            misclassified_preds, misclassified_probs)
    ):
        img = img * std + mean
        img = img.permute(1, 2, 0).numpy().clip(0, 1)
        
        true_label = class_names[true_idx]
        pred_label = class_names[pred_idx]
        confidence = probs[pred_idx].item() * 100
        
        axes[i].imshow(img)
        axes[i].set_title(
            f"True: {true_label}\nPred: {pred_label} ({confidence:.1f}%)",
            color='red',
            fontsize=9
        )
        axes[i].axis('off')
    
    for i in range(len(misclassified_images), len(axes)):
        axes[i].axis('off')
    
    plt.suptitle(f"Misclassified Images - {model_name}", fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    save_path = config.FIGURES_DIR / f"{model_name}_errors.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"💾 Saved error analysis to {save_path}")
    plt.show()


def compare_models(results: List[Dict]):
    """
    Compare multiple model results side by side.
    """
    print("\n" + "="*70)
    print("📊 MODEL COMPARISON")
    print("="*70)
    
    # Print comparison table
    print(f"\n{'Model':<25} {'Accuracy':<15} {'Speed (img/s)':<15}")
    print("-" * 55)
    
    for r in results:
        print(f"{r['model_name']:<25} {r['overall_accuracy']:.2f}%{'':<10} "
              f"{r['images_per_second']:.1f}")
    
    # Bar chart comparison
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    model_names = [r['model_name'] for r in results]
    accuracies = [r['overall_accuracy'] for r in results]
    speeds = [r['images_per_second'] for r in results]
    
    # Accuracy comparison
    bars1 = axes[0].bar(model_names, accuracies, color=['steelblue', 'coral'])
    axes[0].set_ylabel('Accuracy (%)')
    axes[0].set_title('Model Accuracy Comparison')
    axes[0].set_ylim(0, 100)
    for bar, acc in zip(bars1, accuracies):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                     f'{acc:.1f}%', ha='center', fontsize=10)
    
    # Speed comparison
    bars2 = axes[1].bar(model_names, speeds, color=['steelblue', 'coral'])
    axes[1].set_ylabel('Images per Second')
    axes[1].set_title('Inference Speed Comparison')
    for bar, spd in zip(bars2, speeds):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                     f'{spd:.1f}', ha='center', fontsize=10)
    
    plt.tight_layout()
    
    save_path = config.FIGURES_DIR / "model_comparison.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n💾 Comparison saved to {save_path}")
    plt.show()


def main():
    """Main evaluation script."""
    parser = argparse.ArgumentParser(description="Evaluate product classifier")
    parser.add_argument(
        "--model",
        type=str,
        choices=["baseline", "transfer", "both"],
        default="both",
        help="Which model to evaluate"
    )
    parser.add_argument(
        "--transfer-model",
        type=str,
        default=config.TRANSFER_MODEL,
        help="Name of transfer model"
    )
    parser.add_argument(
        "--errors",
        action="store_true",
        help="Show misclassified images"
    )
    
    args = parser.parse_args()
    
    # Get data
    _, _, test_loader = get_dataloaders()
    class_names = get_class_names()
    
    results = []
    
    if args.model in ["baseline", "both"]:
        # Load baseline model
        baseline_path = config.MODELS_DIR / "baseline_cnn_best.pth"
        if baseline_path.exists():
            model = BaselineCNN(num_classes=config.NUM_CLASSES)
            model = load_model(model, baseline_path)
            
            result = evaluate_model(model, test_loader, class_names, "Baseline_CNN")
            results.append(result)
            
            visualize_predictions(model, test_loader, class_names, 
                                  model_name="Baseline_CNN")
            
            if args.errors:
                find_misclassified(model, test_loader, class_names,
                                   model_name="Baseline_CNN")
        else:
            print(f"⚠️  Baseline model not found at {baseline_path}")
    
    if args.model in ["transfer", "both"]:
        # Load transfer model
        transfer_path = config.MODELS_DIR / f"{args.transfer_model}_phase2_best.pth"
        if not transfer_path.exists():
            transfer_path = config.MODELS_DIR / f"{args.transfer_model}_final.pth"
        
        if transfer_path.exists():
            model = create_transfer_model(
                model_name=args.transfer_model,
                num_classes=config.NUM_CLASSES,
                pretrained=False
            )
            model = load_model(model, transfer_path)
            
            result = evaluate_model(model, test_loader, class_names, 
                                    f"Transfer_{args.transfer_model}")
            results.append(result)
            
            visualize_predictions(model, test_loader, class_names,
                                  model_name=f"Transfer_{args.transfer_model}")
            
            if args.errors:
                find_misclassified(model, test_loader, class_names,
                                   model_name=f"Transfer_{args.transfer_model}")
        else:
            print(f"⚠️  Transfer model not found at {transfer_path}")
    
    # Compare if both models evaluated
    if len(results) > 1:
        compare_models(results)
    
    print("\n✅ Evaluation complete!")


if __name__ == "__main__":
    main()
