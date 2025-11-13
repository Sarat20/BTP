"""
Metrics computation and logging utilities
"""

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    roc_auc_score
)
from sklearn.preprocessing import label_binarize
from typing import Dict, List, Optional


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probs: Optional[np.ndarray] = None,
    num_classes: Optional[int] = None,
    average: str = 'weighted'
) -> Dict[str, float]:
    """
    Compute classification metrics including AUC-ROC
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        y_probs: Prediction probabilities for AUC-ROC (optional)
        num_classes: Number of classes (required for AUC-ROC)
        average: Averaging method for multi-class metrics
        
    Returns:
        Dictionary of metrics
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average=average, zero_division=0),
        'recall': recall_score(y_true, y_pred, average=average, zero_division=0),
        'f1_score': f1_score(y_true, y_pred, average=average, zero_division=0),
        'macro_f1': f1_score(y_true, y_pred, average='macro', zero_division=0)
    }
    
    # Compute AUC-ROC if probabilities are provided
    if y_probs is not None and num_classes is not None:
        try:
            # Binarize labels for multi-class AUC
            y_true_bin = label_binarize(y_true, classes=list(range(num_classes)))
            
            # Handle binary case
            if num_classes == 2:
                auc_roc = roc_auc_score(y_true, y_probs[:, 1])
            else:
                auc_roc = roc_auc_score(y_true_bin, y_probs, average=average, multi_class='ovr')
            
            metrics['auc_roc'] = auc_roc
        except Exception as e:
            print(f"Warning: Could not compute AUC-ROC: {e}")
            metrics['auc_roc'] = 0.0
    
    return metrics


def log_metrics(
    metrics: Dict[str, float],
    prefix: str = "",
    print_to_console: bool = True
) -> str:
    """
    Format metrics for logging
    
    Args:
        metrics: Dictionary of metrics
        prefix: Prefix for metric names (e.g., "Train" or "Val")
        print_to_console: Whether to print to console
        
    Returns:
        Formatted string
    """
    log_str = ""
    
    if prefix:
        log_str += f"{prefix} Metrics:\n"
    
    for key, value in metrics.items():
        if isinstance(value, float):
            log_str += f"  {key}: {value:.4f}\n"
        else:
            log_str += f"  {key}: {value}\n"
    
    if print_to_console:
        print(log_str)
    
    return log_str


def get_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str]
) -> str:
    """
    Get detailed classification report
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        class_names: List of class names
        
    Returns:
        Classification report string
    """
    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        digits=4,
        zero_division=0
    )
    
    return report


class AverageMeter:
    """Computes and stores the average and current value"""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    dataloader,
    device: str,
    criterion: torch.nn.Module = None,
    num_classes: int = None
) -> Dict[str, float]:
    """
    Evaluate model on a dataset with comprehensive metrics
    
    Args:
        model: PyTorch model
        dataloader: DataLoader
        device: Device to run on
        criterion: Loss function (optional)
        num_classes: Number of classes (for AUC-ROC)
        
    Returns:
        Dictionary with metrics, predictions, labels, and probabilities
    """
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    total_loss = 0.0
    
    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)
        
        # Forward pass
        outputs = model(images, return_embeddings=False)
        logits = outputs['logits']
        
        # Get probabilities
        probs = torch.softmax(logits, dim=1)
        
        # Predictions
        preds = logits.argmax(dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())
        
        # Loss
        if criterion is not None:
            loss = criterion(logits, labels)
            total_loss += loss.item() * len(images)
    
    # Convert to numpy arrays
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    # Compute comprehensive metrics including AUC-ROC
    metrics = compute_metrics(
        all_labels, 
        all_preds, 
        y_probs=all_probs,
        num_classes=num_classes
    )
    
    if criterion is not None:
        metrics['loss'] = total_loss / len(dataloader.dataset)
    
    return metrics, all_preds, all_labels, all_probs


if __name__ == "__main__":
    # Test metrics
    y_true = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2])
    y_pred = np.array([0, 2, 2, 0, 1, 1, 0, 1, 2])
    
    metrics = compute_metrics(y_true, y_pred)
    log_metrics(metrics, prefix="Test")
    
    print("\nMetrics utilities test successful!")
