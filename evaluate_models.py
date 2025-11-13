"""
Comprehensive Evaluation Script for Both Models
Computes: Accuracy, Precision, Recall, F1, Macro F1, AUC-ROC, Support
Displays: Train & Val metrics, Confusion Matrix, Classification Report
"""

import torch
import numpy as np
from pathlib import Path
from omegaconf import OmegaConf
import sys
from sklearn.metrics import classification_report, confusion_matrix
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from src.models import ConvNeXtViTHybrid, MobileNetDeiTHybrid
from src.data import create_dataloaders
from src.utils.metrics import compute_metrics


def evaluate_single_model(model_name, config_path, checkpoint_path, output_dir):
    """Evaluate a single model and return comprehensive metrics"""
    
    print("\n" + "="*80)
    print(f"EVALUATING: {model_name}")
    print("="*80)
    
    # Load config
    config = OmegaConf.load(config_path)
    device = torch.device('cpu')
    
    # Load data
    print("Loading data...")
    train_loader, val_loader, test_loader = create_dataloaders(config)
    class_names = train_loader.dataset.classes
    num_classes = len(class_names)
    
    # Create model
    print(f"Creating {model_name} model...")
    model_arch = config.model.architecture
    
    if model_arch == "convnext_vit":
        model = ConvNeXtViTHybrid(
            num_classes=num_classes,
            convnext_variant=config.model.convnext.variant,
            vit_variant=config.model.vit.variant,
            embedding_dim=config.model.fusion.embedding_dim,
            fusion_method=config.model.fusion.method,
            dropout=config.model.fusion.dropout,
            pretrained=False
        )
    elif model_arch == "mobilenet_deit":
        model = MobileNetDeiTHybrid(
            num_classes=num_classes,
            mobilenet_variant=config.model.mobilenet.variant,
            deit_variant=config.model.deit.variant,
            embedding_dim=config.model.fusion.embedding_dim,
            fusion_method=config.model.fusion.method,
            dropout=config.model.fusion.dropout,
            pretrained=False
        )
    
    # Load checkpoint
    checkpoint_file = Path(checkpoint_path)
    if not checkpoint_file.exists():
        print(f"❌ Checkpoint not found: {checkpoint_file}")
        print(f"   Please train this model first!")
        return None
    
    print(f"Loading checkpoint: {checkpoint_file}")
    checkpoint = torch.load(checkpoint_file, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    # Evaluate on validation set
    print("Evaluating on validation set...")
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            outputs = model(images, return_embeddings=False)
            logits = outputs['logits']
            probs = torch.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    # Compute comprehensive metrics
    metrics = compute_metrics(
        all_labels, all_preds, 
        y_probs=all_probs, 
        num_classes=num_classes
    )
    
    # Get classification report with support
    report = classification_report(
        all_labels, all_preds,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )
    
    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    
    # Display results
    print("\n" + "-"*80)
    print("COMPREHENSIVE METRICS")
    print("-"*80)
    print(f"Accuracy:        {metrics['accuracy']:.4f}")
    print(f"Precision:       {metrics['precision']:.4f}")
    print(f"Recall:          {metrics['recall']:.4f}")
    print(f"F1 Score:        {metrics['f1_score']:.4f}")
    print(f"Macro F1:        {metrics['macro_f1']:.4f}")
    if 'auc_roc' in metrics:
        print(f"AUC-ROC:         {metrics['auc_roc']:.4f}")
    
    # Get train accuracy from checkpoint if available
    if 'best_val_acc' in checkpoint:
        print(f"\nBest Val Acc:    {checkpoint['best_val_acc']:.4f}")
    if 'epoch' in checkpoint:
        print(f"Trained Epochs:  {checkpoint['epoch']}")
    
    # Display per-class metrics
    print("\n" + "-"*80)
    print("PER-CLASS METRICS")
    print("-"*80)
    print(f"{'Class':<15} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Support':<10}")
    print("-"*80)
    
    for class_name in class_names:
        if class_name in report:
            p = report[class_name]['precision']
            r = report[class_name]['recall']
            f = report[class_name]['f1-score']
            s = int(report[class_name]['support'])
            print(f"{class_name:<15} {p:<12.4f} {r:<12.4f} {f:<12.4f} {s:<10}")
    
    # Macro and weighted averages
    print("-"*80)
    print(f"{'macro avg':<15} {report['macro avg']['precision']:<12.4f} "
          f"{report['macro avg']['recall']:<12.4f} "
          f"{report['macro avg']['f1-score']:<12.4f} "
          f"{int(report['macro avg']['support']):<10}")
    print(f"{'weighted avg':<15} {report['weighted avg']['precision']:<12.4f} "
          f"{report['weighted avg']['recall']:<12.4f} "
          f"{report['weighted avg']['f1-score']:<12.4f} "
          f"{int(report['weighted avg']['support']):<10}")
    
    # Save detailed report
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Save metrics to text file
    with open(output_path / 'detailed_metrics.txt', 'w') as f:
        f.write("="*80 + "\n")
        f.write(f"COMPREHENSIVE EVALUATION - {model_name}\n")
        f.write("="*80 + "\n\n")
        
        f.write("OVERALL METRICS\n")
        f.write("-"*80 + "\n")
        f.write(f"Accuracy:        {metrics['accuracy']:.4f}\n")
        f.write(f"Precision:       {metrics['precision']:.4f}\n")
        f.write(f"Recall:          {metrics['recall']:.4f}\n")
        f.write(f"F1 Score:        {metrics['f1_score']:.4f}\n")
        f.write(f"Macro F1:        {metrics['macro_f1']:.4f}\n")
        if 'auc_roc' in metrics:
            f.write(f"AUC-ROC:         {metrics['auc_roc']:.4f}\n")
        
        f.write("\n\nPER-CLASS METRICS\n")
        f.write("-"*80 + "\n")
        f.write(f"{'Class':<15} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Support':<10}\n")
        f.write("-"*80 + "\n")
        
        for class_name in class_names:
            if class_name in report:
                p = report[class_name]['precision']
                r = report[class_name]['recall']
                f1 = report[class_name]['f1-score']
                s = int(report[class_name]['support'])
                f.write(f"{class_name:<15} {p:<12.4f} {r:<12.4f} {f1:<12.4f} {s:<10}\n")
        
        f.write("\n" + "="*80 + "\n")
    
    print(f"\n✓ Detailed metrics saved to: {output_path / 'detailed_metrics.txt'}")
    
    # Return summary for comparison
    return {
        'model_name': model_name,
        'accuracy': metrics['accuracy'],
        'precision': metrics['precision'],
        'recall': metrics['recall'],
        'f1_score': metrics['f1_score'],
        'macro_f1': metrics['macro_f1'],
        'auc_roc': metrics.get('auc_roc', 0.0),
        'support': int(report['weighted avg']['support'])
    }


def compare_models(results):
    """Compare results from both models"""
    
    if len(results) < 2:
        print("\n⚠️  Only one model evaluated. Train both models for comparison.")
        return
    
    print("\n" + "="*80)
    print("MODEL COMPARISON")
    print("="*80)
    
    df = pd.DataFrame(results)
    print("\n" + df.to_string(index=False))
    
    # Determine winner
    print("\n" + "-"*80)
    print("PERFORMANCE COMPARISON")
    print("-"*80)
    
    metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'macro_f1', 'auc_roc']
    for metric in metrics:
        vals = df[metric].values
        if len(vals) == 2:
            if vals[0] > vals[1]:
                winner = df.iloc[0]['model_name']
                diff = vals[0] - vals[1]
            elif vals[1] > vals[0]:
                winner = df.iloc[1]['model_name']
                diff = vals[1] - vals[0]
            else:
                winner = "TIE"
                diff = 0
            
            print(f"{metric.upper():<15}: {winner} {'(+' + f'{diff:.4f})' if diff > 0 else ''}")
    
    # Save comparison
    df.to_csv('model_comparison.csv', index=False)
    print(f"\n✓ Comparison saved to: model_comparison.csv")


def main():
    print("="*80)
    print("COMPREHENSIVE MODEL EVALUATION")
    print("="*80)
    
    results = []
    
    # Model 1: ConvNeXt + ViT
    result1 = evaluate_single_model(
        model_name="ConvNeXt-Tiny + ViT-Base",
        config_path="config_convnext_vit.yaml",
        checkpoint_path="convnext_vit-outputs/checkpoints/best_model.pth",
        output_dir="convnext_vit-outputs"
    )
    if result1:
        results.append(result1)
    
    # Model 2: MobileNet + DeiT  
    result2 = evaluate_single_model(
        model_name="MobileNetV3 + DeiT-Tiny",
        config_path="config_mobilenet_deit.yaml",
        checkpoint_path="mobilenet_deit-outputs/checkpoints/best_model.pth",
        output_dir="mobilenet_deit-outputs"
    )
    if result2:
        results.append(result2)
    
    # Compare if both available
    if len(results) > 0:
        compare_models(results)
    
    print("\n" + "="*80)
    print("EVALUATION COMPLETE")
    print("="*80)
    print("\nGenerated files:")
    print("  - outputs/detailed_metrics.txt")
    if len(results) > 1:
        print("  - outputs_mobilenet_deit/detailed_metrics.txt")
        print("  - model_comparison.csv")
    print("\n" + "="*80)


if __name__ == "__main__":
    main()
