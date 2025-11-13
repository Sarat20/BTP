"""
Dataset and DataLoader utilities for ASL Gesture Recognition
"""

import os
from pathlib import Path
from typing import Optional, Tuple, Callable

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
from sklearn.model_selection import train_test_split


class GestureDataset(Dataset):
    """
    ASL Gesture Recognition Dataset
    """
    
    def __init__(
        self,
        root_dir: str,
        transform: Optional[Callable] = None,
        class_to_idx: Optional[dict] = None
    ):
        """
        Args:
            root_dir: Root directory with class subdirectories
            transform: Optional transform to apply to images
            class_to_idx: Optional mapping of class names to indices
        """
        self.root_dir = Path(root_dir)
        self.transform = transform
        
        # Scan directory structure
        self.samples = []
        self.classes = sorted([d.name for d in self.root_dir.iterdir() if d.is_dir()])
        
        # Create class to index mapping
        if class_to_idx is None:
            self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.classes)}
        else:
            self.class_to_idx = class_to_idx
        
        # Collect all image paths and labels
        valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
        
        for class_name in self.classes:
            class_dir = self.root_dir / class_name
            class_idx = self.class_to_idx[class_name]
            
            for img_path in class_dir.iterdir():
                if img_path.suffix.lower() in valid_extensions:
                    self.samples.append((str(img_path), class_idx))
        
        print(f"Found {len(self.samples)} images in {len(self.classes)} classes")
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Returns:
            image: [3, H, W] tensor
            label: class index
        """
        img_path, label = self.samples[idx]
        
        # Load image
        image = Image.open(img_path).convert('RGB')
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        return image, label
    
    def get_class_distribution(self) -> dict:
        """Get distribution of samples per class"""
        distribution = {}
        for _, label in self.samples:
            class_name = self.classes[label]
            distribution[class_name] = distribution.get(class_name, 0) + 1
        return distribution


def get_transforms(config: dict, split: str = 'train') -> transforms.Compose:
    """
    Get data transforms based on configuration
    
    Args:
        config: Configuration dictionary
        split: 'train', 'val', or 'test'
        
    Returns:
        Composed transforms
    """
    img_size = config['data']['image_size']
    aug_config = config['augmentation']
    
    if split == 'train':
        transform_list = [
            transforms.Resize((img_size, img_size)),
        ]
        
        # Add training augmentations
        if aug_config['train']['random_resized_crop']:
            transform_list.append(
                transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0))
            )
        
        if aug_config['train']['horizontal_flip']:
            transform_list.append(transforms.RandomHorizontalFlip())
        
        if aug_config['train']['vertical_flip']:
            transform_list.append(transforms.RandomVerticalFlip())
        
        if aug_config['train']['rotation_degrees'] > 0:
            transform_list.append(
                transforms.RandomRotation(aug_config['train']['rotation_degrees'])
            )
        
        # Color jitter
        cj = aug_config['train']['color_jitter']
        if cj:
            transform_list.append(
                transforms.ColorJitter(
                    brightness=cj['brightness'],
                    contrast=cj['contrast'],
                    saturation=cj['saturation'],
                    hue=cj['hue']
                )
            )
        
        # Standard transforms
        transform_list.extend([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        
        # Random erasing
        if aug_config['train']['random_erasing'] > 0:
            transform_list.append(
                transforms.RandomErasing(
                    p=aug_config['train']['random_erasing']
                )
            )
    
    else:  # val/test
        transform_list = [
            transforms.Resize((img_size + 32, img_size + 32)),
        ]
        
        if aug_config['test']['center_crop']:
            transform_list.append(transforms.CenterCrop(img_size))
        else:
            transform_list.append(transforms.Resize((img_size, img_size)))
        
        transform_list.extend([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    
    return transforms.Compose(transform_list)


def create_dataloaders(config: dict) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test dataloaders
    
    Args:
        config: Configuration dictionary
        
    Returns:
        train_loader, val_loader, test_loader
    """
    data_config = config['data']
    batch_size = config['training']['batch_size']
    
    # Get transforms
    train_transform = get_transforms(config, 'train')
    val_transform = get_transforms(config, 'val')
    
    # Create full dataset
    full_dataset = GestureDataset(
        root_dir=data_config['root_dir'],
        transform=train_transform
    )
    
    # Store original dataset attributes (needed for both subset and full dataset)
    dataset_root_dir = full_dataset.root_dir
    dataset_classes = full_dataset.classes
    dataset_class_to_idx = full_dataset.class_to_idx
    all_samples = full_dataset.samples
    
    # Use subset if specified for faster training
    if 'subset_size' in data_config and data_config['subset_size'] > 0:
        import random
        subset_size = min(data_config['subset_size'], len(full_dataset))
        indices = random.sample(range(len(full_dataset)), subset_size)
        
        # Create subset and attach attributes
        full_dataset = torch.utils.data.Subset(full_dataset, indices)
        full_dataset.root_dir = dataset_root_dir
        full_dataset.classes = dataset_classes
        full_dataset.class_to_idx = dataset_class_to_idx
        full_dataset.samples = [all_samples[i] for i in indices]
        
        print(f"✓ Using subset of {subset_size} samples for quick training")
    else:
        # Ensure attributes are accessible even for full dataset
        full_dataset.root_dir = dataset_root_dir
        full_dataset.classes = dataset_classes
        full_dataset.class_to_idx = dataset_class_to_idx
        full_dataset.samples = all_samples
    
    # Split into train and validation
    train_size = int(data_config['train_split'] * len(full_dataset))
    val_size = len(full_dataset) - train_size
    
    # Get indices for split
    indices = list(range(len(full_dataset)))
    train_indices, val_indices = train_test_split(
        indices,
        train_size=train_size,
        random_state=config['hardware']['seed'],
        stratify=[full_dataset.samples[i][1] for i in indices]
    )
    
    # Create train dataset
    train_samples = [full_dataset.samples[i] for i in train_indices]
    train_dataset = GestureDataset.__new__(GestureDataset)
    train_dataset.root_dir = full_dataset.root_dir
    train_dataset.transform = train_transform
    train_dataset.classes = full_dataset.classes
    train_dataset.class_to_idx = full_dataset.class_to_idx
    train_dataset.samples = train_samples
    
    # Create val dataset
    val_samples = [full_dataset.samples[i] for i in val_indices]
    val_dataset = GestureDataset.__new__(GestureDataset)
    val_dataset.root_dir = full_dataset.root_dir
    val_dataset.transform = val_transform
    val_dataset.classes = full_dataset.classes
    val_dataset.class_to_idx = full_dataset.class_to_idx
    val_dataset.samples = val_samples
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    
    # Create test dataset if exists
    test_dataset = None
    if os.path.exists(data_config['test_dir']):
        test_dataset = GestureDataset(
            root_dir=data_config['test_dir'],
            transform=val_transform,
            class_to_idx=full_dataset.class_to_idx
        )
        print(f"Test samples: {len(test_dataset)}")
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=data_config['num_workers'],
        pin_memory=data_config['pin_memory'],
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=data_config['num_workers'],
        pin_memory=data_config['pin_memory']
    )
    
    test_loader = None
    if test_dataset:
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=data_config['num_workers'],
            pin_memory=data_config['pin_memory']
        )
    
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # Test dataset
    from omegaconf import OmegaConf
    
    config = OmegaConf.load("config.yaml")
    train_loader, val_loader, test_loader = create_dataloaders(config)
    
    print("\nTesting dataloader...")
    images, labels = next(iter(train_loader))
    print(f"Batch shape: {images.shape}")
    print(f"Labels shape: {labels.shape}")
    print("Dataset test successful!")
