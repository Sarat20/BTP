"""
Visualization utilities for BTP project
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from typing import Dict, List, Optional
import torch
from pathlib import Path


def plot_tsne_clustering(
    embeddings: np.ndarray,
    true_labels: np.ndarray,
    cluster_labels: np.ndarray,
    class_names: List[str],
    save_path: Optional[str] = None,
    perplexity: int = 30
):
    """
    Create t-SNE visualization comparing true labels vs discovered clusters
    
    Args:
        embeddings: [N, D] embeddings
        true_labels: [N,] ground truth labels
        cluster_labels: [N,] predicted clusters
        class_names: List of class names
        save_path: Path to save figure
        perplexity: t-SNE perplexity
    """
    print("Computing t-SNE projection...")
    
    # Compute t-SNE
    tsne = TSNE(
        n_components=2,
        perplexity=min(perplexity, len(embeddings) - 1),
        random_state=42,
        n_iter=1000
    )
    embeddings_2d = tsne.fit_transform(embeddings)
    
    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    
    # Plot 1: True Labels
    scatter1 = axes[0].scatter(
        embeddings_2d[:, 0],
        embeddings_2d[:, 1],
        c=true_labels,
        cmap='tab20',
        alpha=0.7,
        s=50,
        edgecolors='black',
        linewidth=0.5
    )
    axes[0].set_title('t-SNE: True Labels', fontsize=16, fontweight='bold')
    axes[0].set_xlabel('t-SNE Dimension 1', fontsize=12)
    axes[0].set_ylabel('t-SNE Dimension 2', fontsize=12)
    axes[0].grid(True, alpha=0.3)
    
    # Add legend for true labels (if not too many classes)
    if len(class_names) <= 15:
        legend1 = axes[0].legend(
            handles=scatter1.legend_elements()[0],
            labels=class_names,
            loc='upper left',
            bbox_to_anchor=(1, 1),
            fontsize=8
        )
    
    # Plot 2: Discovered Clusters
    scatter2 = axes[1].scatter(
        embeddings_2d[:, 0],
        embeddings_2d[:, 1],
        c=cluster_labels,
        cmap='tab20',
        alpha=0.7,
        s=50,
        edgecolors='black',
        linewidth=0.5
    )
    axes[1].set_title('t-SNE: Discovered Clusters (Chinese Whispers)', 
                      fontsize=16, fontweight='bold')
    axes[1].set_xlabel('t-SNE Dimension 1', fontsize=12)
    axes[1].set_ylabel('t-SNE Dimension 2', fontsize=12)
    axes[1].grid(True, alpha=0.3)
    
    plt.suptitle('Clustering Analysis', fontsize=18, fontweight='bold', y=0.98)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved t-SNE plot to {save_path}")
    
    plt.show()
    plt.close()


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    save_path: Optional[str] = None,
    normalize: bool = True
):
    """
    Plot confusion matrix
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        class_names: List of class names
        save_path: Path to save figure
        normalize: Normalize confusion matrix
    """
    from sklearn.metrics import confusion_matrix
    
    cm = confusion_matrix(y_true, y_pred)
    
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = '.2f'
        title = 'Normalized Confusion Matrix'
    else:
        fmt = 'd'
        title = 'Confusion Matrix'
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 10))
    
    sns.heatmap(
        cm,
        annot=True,
        fmt=fmt,
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        cbar_kws={'label': 'Count' if not normalize else 'Proportion'}
    )
    
    ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_ylabel('True Label', fontsize=12)
    
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved confusion matrix to {save_path}")
    
    plt.show()
    plt.close()


def plot_training_curves(
    history: Dict[str, List[float]],
    save_path: Optional[str] = None
):
    """
    Plot training and validation curves
    
    Args:
        history: Dictionary with 'train_loss', 'val_loss', 'train_acc', 'val_acc'
        save_path: Path to save figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Loss plot
    axes[0].plot(epochs, history['train_loss'], 'b-o', label='Train Loss', linewidth=2)
    axes[0].plot(epochs, history['val_loss'], 'r-s', label='Val Loss', linewidth=2)
    axes[0].set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy plot
    axes[1].plot(epochs, history['train_acc'], 'b-o', label='Train Acc', linewidth=2)
    axes[1].plot(epochs, history['val_acc'], 'r-s', label='Val Acc', linewidth=2)
    axes[1].set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy', fontsize=12)
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved training curves to {save_path}")
    
    plt.show()
    plt.close()


def plot_gradcam_samples(
    images: List[np.ndarray],
    heatmaps: List[np.ndarray],
    predictions: List[str],
    true_labels: List[str],
    save_path: Optional[str] = None,
    max_samples: int = 16
):
    """
    Plot Grad-CAM visualizations for multiple samples
    
    Args:
        images: List of original images
        heatmaps: List of Grad-CAM heatmaps
        predictions: List of predicted class names
        true_labels: List of true class names
        save_path: Path to save figure
        max_samples: Maximum number of samples to display
    """
    n_samples = min(len(images), max_samples)
    n_cols = 4
    n_rows = (n_samples + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows))
    axes = axes.flatten() if n_samples > 1 else [axes]
    
    for idx in range(n_samples):
        ax = axes[idx]
        
        # Display Grad-CAM overlay
        ax.imshow(heatmaps[idx])
        
        # Title with prediction and true label
        color = 'green' if predictions[idx] == true_labels[idx] else 'red'
        title = f"Pred: {predictions[idx]}\nTrue: {true_labels[idx]}"
        ax.set_title(title, fontsize=10, color=color, fontweight='bold')
        ax.axis('off')
    
    # Hide extra subplots
    for idx in range(n_samples, len(axes)):
        axes[idx].axis('off')
    
    plt.suptitle('Grad-CAM Visualizations', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved Grad-CAM samples to {save_path}")
    
    plt.show()
    plt.close()


def plot_cluster_size_distribution(
    cluster_labels: np.ndarray,
    save_path: Optional[str] = None
):
    """
    Plot distribution of cluster sizes
    
    Args:
        cluster_labels: Cluster assignments
        save_path: Path to save figure
    """
    unique, counts = np.unique(cluster_labels, return_counts=True)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.bar(range(len(counts)), sorted(counts, reverse=True))
    ax.set_title('Cluster Size Distribution', fontsize=14, fontweight='bold')
    ax.set_xlabel('Cluster Index (sorted by size)', fontsize=12)
    ax.set_ylabel('Number of Samples', fontsize=12)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add statistics
    stats_text = f"Total Clusters: {len(unique)}\n"
    stats_text += f"Mean Size: {counts.mean():.1f}\n"
    stats_text += f"Median Size: {np.median(counts):.1f}\n"
    stats_text += f"Std Dev: {counts.std():.1f}"
    
    ax.text(
        0.95, 0.95, stats_text,
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment='top',
        horizontalalignment='right',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    )
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved cluster distribution to {save_path}")
    
    plt.show()
    plt.close()


def save_metrics_report(
    metrics: Dict,
    save_path: str
):
    """
    Save metrics to a text file
    
    Args:
        metrics: Dictionary of metrics
        save_path: Path to save report
    """
    with open(save_path, 'w') as f:
        f.write("="*70 + "\n")
        f.write("BTP PROJECT - EVALUATION METRICS\n")
        f.write("="*70 + "\n\n")
        
        for key, value in metrics.items():
            if isinstance(value, float):
                f.write(f"{key}: {value:.4f}\n")
            else:
                f.write(f"{key}: {value}\n")
        
        f.write("\n" + "="*70 + "\n")
    
    print(f"Saved metrics report to {save_path}")


if __name__ == "__main__":
    print("Visualization utilities module")
    print("Functions available:")
    print("- plot_tsne_clustering")
    print("- plot_confusion_matrix")
    print("- plot_training_curves")
    print("- plot_gradcam_samples")
    print("- plot_cluster_size_distribution")
    print("- save_metrics_report")
