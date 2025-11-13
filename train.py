"""
Main Training Script for BTP Project
Interpretable Gesture Recognition using ConvNeXt-Tiny + ViT-Base
"""

import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
import numpy as np
from pathlib import Path
from tqdm import tqdm
import yaml
from omegaconf import OmegaConf

# Optional TensorBoard import
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False
    print("Warning: TensorBoard not available. Logging disabled.")

# Import project modules
from src.models import ConvNeXtViTHybrid, MobileNetDeiTHybrid
from src.data import create_dataloaders
from src.utils import (
    plot_confusion_matrix,
    plot_training_curves,
    compute_metrics,
    evaluate_model,
    save_metrics_report,
    AverageMeter
)


def set_seed(seed: int):
    """Set random seed for reproducibility"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    import random
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_one_epoch(
    model: nn.Module,
    train_loader,
    criterion,
    optimizer,
    device: str,
    epoch: int,
    writer: SummaryWriter = None,
    grad_clip: float = None
) -> dict:
    """Train for one epoch"""
    model.train()
    
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()
    
    pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
    
    for batch_idx, (images, labels) in enumerate(pbar):
        images = images.to(device)
        labels = labels.to(device)
        
        # Forward pass
        outputs = model(images, return_embeddings=False)
        logits = outputs['logits']
        
        # Compute loss
        loss = criterion(logits, labels)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping
        if grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        
        optimizer.step()
        
        # Compute accuracy
        preds = logits.argmax(dim=1)
        acc = (preds == labels).float().mean()
        
        # Update meters
        loss_meter.update(loss.item(), images.size(0))
        acc_meter.update(acc.item(), images.size(0))
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{loss_meter.avg:.4f}',
            'acc': f'{acc_meter.avg:.4f}'
        })
        
        # Log to tensorboard
        if writer and batch_idx % 10 == 0:
            step = epoch * len(train_loader) + batch_idx
            writer.add_scalar('Train/BatchLoss', loss.item(), step)
            writer.add_scalar('Train/BatchAcc', acc.item(), step)
    
    return {
        'loss': loss_meter.avg,
        'accuracy': acc_meter.avg
    }


def validate(
    model: nn.Module,
    val_loader,
    criterion,
    device: str,
    num_classes: int
) -> dict:
    """Validate model with comprehensive metrics"""
    metrics, preds, labels, probs = evaluate_model(
        model, val_loader, device, criterion, num_classes=num_classes
    )
    return metrics, preds, labels, probs


def main(args):
    """Main training function"""
    
    # Load configuration
    print("Loading configuration...")
    config = OmegaConf.load(args.config)
    
    # Override config with command line arguments
    if args.batch_size:
        config.training.batch_size = args.batch_size
    if args.epochs:
        config.training.epochs = args.epochs
    if args.lr:
        config.training.learning_rate = args.lr
    
    # Set seed
    set_seed(config.hardware.seed)
    
    # Setup device
    device = torch.device(config.hardware.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create output directories
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    (output_dir / 'checkpoints').mkdir(exist_ok=True)
    (output_dir / 'visualizations').mkdir(exist_ok=True)
    # XAI directory creation removed
    
    # Setup tensorboard
    writer = None
    if config.logging.use_tensorboard and TENSORBOARD_AVAILABLE:
        log_dir = output_dir / 'tensorboard'
        writer = SummaryWriter(log_dir)
        print(f"Tensorboard logging to {log_dir}")
    elif config.logging.use_tensorboard and not TENSORBOARD_AVAILABLE:
        print("Warning: TensorBoard requested but not available")
    
    # Create dataloaders
    print("\n" + "="*70)
    print("LOADING DATA")
    print("="*70)
    train_loader, val_loader, test_loader = create_dataloaders(config)
    
    # Get class names
    class_names = train_loader.dataset.classes
    num_classes = len(class_names)
    print(f"Number of classes: {num_classes}")
    print(f"Class names: {class_names}")
    
    # Create model
    print("\n" + "="*70)
    print("CREATING MODEL")
    print("="*70)
    config.data.num_classes = num_classes
    
    # Select model architecture based on config
    model_arch = config.model.architecture
    print(f"Model Architecture: {model_arch}")
    
    if model_arch == "convnext_vit":
        model = ConvNeXtViTHybrid(
            num_classes=num_classes,
            convnext_variant=config.model.convnext.variant,
            vit_variant=config.model.vit.variant,
            embedding_dim=config.model.fusion.embedding_dim,
            fusion_method=config.model.fusion.method,
            dropout=config.model.fusion.dropout,
            pretrained=config.model.convnext.pretrained,
            freeze_convnext=config.model.convnext.freeze_layers,
            freeze_vit=config.model.vit.freeze_layers
        )
    elif model_arch == "mobilenet_deit":
        model = MobileNetDeiTHybrid(
            num_classes=num_classes,
            mobilenet_variant=config.model.mobilenet.variant,
            deit_variant=config.model.deit.variant,
            embedding_dim=config.model.fusion.embedding_dim,
            fusion_method=config.model.fusion.method,
            dropout=config.model.fusion.dropout,
            pretrained=config.model.mobilenet.pretrained,
            freeze_mobilenet=config.model.mobilenet.freeze_layers,
            freeze_deit=config.model.deit.freeze_layers
        )
    else:
        raise ValueError(f"Unknown model architecture: {model_arch}")
    
    model = model.to(device)
    
    # Loss function
    if config.loss.type == 'cross_entropy':
        criterion = nn.CrossEntropyLoss(label_smoothing=config.loss.label_smoothing)
    else:
        criterion = nn.CrossEntropyLoss()
    
    # Optimizer
    if config.training.optimizer == 'adamw':
        optimizer = optim.AdamW(
            model.parameters(),
            lr=config.training.learning_rate,
            weight_decay=config.training.weight_decay
        )
    elif config.training.optimizer == 'adam':
        optimizer = optim.Adam(
            model.parameters(),
            lr=config.training.learning_rate
        )
    else:
        optimizer = optim.SGD(
            model.parameters(),
            lr=config.training.learning_rate,
            momentum=0.9,
            weight_decay=config.training.weight_decay
        )
    
    # Learning rate scheduler
    if config.training.scheduler == 'cosine':
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=config.training.epochs - config.training.warmup_epochs
        )
    elif config.training.scheduler == 'plateau':
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=5
        )
    else:
        scheduler = None
    
    # Training loop
    print("\n" + "="*70)
    print("STARTING TRAINING")
    print("="*70)
    
    best_val_acc = 0.0
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    for epoch in range(1, config.training.epochs + 1):
        print(f"\nEpoch {epoch}/{config.training.epochs}")
        print("-" * 70)
        
        # Train
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer,
            device, epoch, writer, config.training.gradient_clip
        )
        
        # Validate
        val_metrics, val_preds, val_labels, val_probs = validate(
            model, val_loader, criterion, device, num_classes
        )
        
        # Update history
        history['train_loss'].append(train_metrics['loss'])
        history['train_acc'].append(train_metrics['accuracy'])
        history['val_loss'].append(val_metrics['loss'])
        history['val_acc'].append(val_metrics['accuracy'])
        
        # Print metrics
        print(f"\nTrain Loss: {train_metrics['loss']:.4f} | "
              f"Train Acc: {train_metrics['accuracy']:.4f}")
        print(f"Val Loss: {val_metrics['loss']:.4f} | "
              f"Val Acc: {val_metrics['accuracy']:.4f}")
        
        # Log to tensorboard
        if writer:
            writer.add_scalar('Train/Loss', train_metrics['loss'], epoch)
            writer.add_scalar('Train/Accuracy', train_metrics['accuracy'], epoch)
            writer.add_scalar('Val/Loss', val_metrics['loss'], epoch)
            writer.add_scalar('Val/Accuracy', val_metrics['accuracy'], epoch)
            writer.add_scalar('Learning_Rate', optimizer.param_groups[0]['lr'], epoch)
        
        # Update scheduler
        if scheduler:
            if isinstance(scheduler, ReduceLROnPlateau):
                scheduler.step(val_metrics['loss'])
            else:
                scheduler.step()
        
        # Save best model
        if val_metrics['accuracy'] > best_val_acc:
            best_val_acc = val_metrics['accuracy']
            checkpoint_path = output_dir / 'checkpoints' / 'best_model.pth'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': best_val_acc,
                'config': config
            }, checkpoint_path)
            print(f"✓ Saved best model (Val Acc: {best_val_acc:.4f})")
        
        # Periodic checkpoints
        if epoch % config.training.save_every == 0:
            checkpoint_path = output_dir / 'checkpoints' / f'checkpoint_epoch_{epoch}.pth'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_metrics['accuracy']
            }, checkpoint_path)
        
        # Clustering step removed per updated scope
    
    # Training complete
    print("\n" + "="*70)
    print("TRAINING COMPLETE")
    print("="*70)
    print(f"Best Validation Accuracy: {best_val_acc:.4f}")
    
    # Plot training curves
    plot_training_curves(
        history,
        save_path=output_dir / 'visualizations' / 'training_curves.png'
    )
    
    # Load best model
    checkpoint = torch.load(output_dir / 'checkpoints' / 'best_model.pth', 
                          map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Final evaluation
    print("\n" + "="*70)
    print("FINAL EVALUATION")
    print("="*70)
    
    val_metrics, val_preds, val_labels, val_probs = validate(model, val_loader, criterion, device, num_classes)
    
    print(f"\nFinal Validation Metrics:")
    print(f"  Accuracy:   {val_metrics['accuracy']:.4f}")
    print(f"  Precision:  {val_metrics['precision']:.4f}")
    print(f"  Recall:     {val_metrics['recall']:.4f}")
    print(f"  F1 Score:   {val_metrics['f1_score']:.4f}")
    print(f"  Macro F1:   {val_metrics['macro_f1']:.4f}")
    if 'auc_roc' in val_metrics:
        print(f"  AUC-ROC:    {val_metrics['auc_roc']:.4f}")
    if 'loss' in val_metrics:
        print(f"  Val Loss:   {val_metrics['loss']:.4f}")
    print(f"  Support:    {len(val_labels)} samples")
    
    # Get detailed classification report
    from sklearn.metrics import classification_report
    print("\n" + "="*70)
    print("CLASSIFICATION REPORT")
    print("="*70)
    report = classification_report(val_labels, val_preds, target_names=class_names, 
                                   digits=4, zero_division=0)
    print(report)
    
    # Confusion matrix
    plot_confusion_matrix(
        val_labels, val_preds, class_names,
        save_path=output_dir / 'visualizations' / 'confusion_matrix.png'
    )
    
    # Grad-CAM section removed per updated scope
    
    # Save final metrics
    save_metrics_report(
        val_metrics,
        output_dir / 'final_metrics.txt'
    )
    
    if writer:
        writer.close()
    
    print("\n✓ Training pipeline complete!")
    print(f"✓ All outputs saved to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train BTP Gesture Recognition Model")
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--output_dir', type=str, default='outputs',
                       help='Output directory for checkpoints and logs')
    parser.add_argument('--batch_size', type=int, default=None,
                       help='Batch size (overrides config)')
    parser.add_argument('--epochs', type=int, default=None,
                       help='Number of epochs (overrides config)')
    parser.add_argument('--lr', type=float, default=None,
                       help='Learning rate (overrides config)')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')
    
    args = parser.parse_args()
    
    main(args)
