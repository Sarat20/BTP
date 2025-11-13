"""
Embedding Extractor for Chinese Whispers Clustering
Extracts and caches embeddings from the trained model
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple
from tqdm import tqdm


class EmbeddingExtractor:
    """
    Extracts embeddings from model for clustering and analysis
    """
    
    def __init__(
        self, 
        model: nn.Module, 
        device: str = 'cuda'
    ):
        """
        Args:
            model: Trained model with get_embeddings method
            device: Device to run extraction on
        """
        self.model = model
        self.device = device
        self.model.eval()
        self.model.to(device)
    
    @torch.no_grad()
    def extract_from_loader(
        self, 
        dataloader, 
        max_samples: int = None
    ) -> Tuple[np.ndarray, np.ndarray, List]:
        """
        Extract embeddings from a DataLoader
        
        Args:
            dataloader: PyTorch DataLoader
            max_samples: Maximum number of samples to extract (None = all)
            
        Returns:
            embeddings: [N, embedding_dim] numpy array
            labels: [N,] numpy array of ground truth labels
            images: List of sample images for visualization
        """
        embeddings_list = []
        labels_list = []
        images_list = []
        
        total_samples = 0
        
        print("Extracting embeddings...")
        for batch_idx, (images, labels) in enumerate(tqdm(dataloader)):
            if max_samples and total_samples >= max_samples:
                break
            
            # Move to device
            images = images.to(self.device)
            
            # Extract embeddings
            batch_embeddings = self.model.get_embeddings(images)
            
            # Store
            embeddings_list.append(batch_embeddings.cpu().numpy())
            labels_list.append(labels.numpy())
            
            # Store some sample images for visualization
            if len(images_list) < 100:
                images_list.extend(images.cpu().numpy())
            
            total_samples += len(images)
        
        # Concatenate all
        embeddings = np.concatenate(embeddings_list, axis=0)
        labels = np.concatenate(labels_list, axis=0)
        
        print(f"Extracted {len(embeddings)} embeddings")
        print(f"Embedding shape: {embeddings.shape}")
        print(f"Unique labels: {len(np.unique(labels))}")
        
        return embeddings, labels, images_list[:100]
    
    @torch.no_grad()
    def extract_from_images(
        self, 
        images: torch.Tensor
    ) -> np.ndarray:
        """
        Extract embeddings from a batch of images
        
        Args:
            images: [B, C, H, W] tensor
            
        Returns:
            embeddings: [B, embedding_dim] numpy array
        """
        images = images.to(self.device)
        embeddings = self.model.get_embeddings(images)
        return embeddings.cpu().numpy()
    
    def compute_similarity_matrix(
        self, 
        embeddings: np.ndarray,
        metric: str = 'cosine'
    ) -> np.ndarray:
        """
        Compute pairwise similarity matrix
        
        Args:
            embeddings: [N, D] embeddings
            metric: Similarity metric ('cosine', 'euclidean', 'correlation')
            
        Returns:
            similarity_matrix: [N, N] similarity scores
        """
        from sklearn.metrics.pairwise import cosine_similarity
        from scipy.spatial.distance import cdist
        
        if metric == 'cosine':
            similarity = cosine_similarity(embeddings)
        elif metric == 'euclidean':
            distances = cdist(embeddings, embeddings, metric='euclidean')
            # Convert distances to similarities
            similarity = 1 / (1 + distances)
        elif metric == 'correlation':
            similarity = np.corrcoef(embeddings)
        else:
            raise ValueError(f"Unknown metric: {metric}")
        
        return similarity
    
    def save_embeddings(
        self, 
        embeddings: np.ndarray, 
        labels: np.ndarray, 
        filepath: str
    ):
        """Save embeddings and labels to file"""
        np.savez_compressed(
            filepath,
            embeddings=embeddings,
            labels=labels
        )
        print(f"Embeddings saved to {filepath}")
    
    @staticmethod
    def load_embeddings(filepath: str) -> Tuple[np.ndarray, np.ndarray]:
        """Load embeddings and labels from file"""
        data = np.load(filepath)
        return data['embeddings'], data['labels']
