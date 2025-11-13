"""
ConvNeXt-Tiny + ViT-Base Hybrid Model for Interpretable Gesture Recognition
Combines CNN (ConvNeXt) and Transformer (ViT) features for robust representation learning
"""

import torch
import torch.nn as nn
import timm
from typing import Dict, Optional, Tuple


class ConvNeXtViTHybrid(nn.Module):
    """
    Hybrid model combining ConvNeXt-Tiny and ViT-Base
    
    Architecture:
    1. ConvNeXt-Tiny: Extracts local spatial features (hierarchical)
    2. ViT-Base: Captures global context via self-attention
    3. Fusion Layer: Combines both representations
    4. Embedding Layer: Creates interpretable feature space
    5. Classification Head: Final predictions
    """
    
    def __init__(
        self,
        num_classes: int,
        convnext_variant: str = "convnext_tiny",
        vit_variant: str = "vit_base_patch16_224",
        embedding_dim: int = 512,
        fusion_method: str = "concatenate",
        dropout: float = 0.3,
        pretrained: bool = True,
        freeze_convnext: int = 0,
        freeze_vit: int = 0
    ):
        super(ConvNeXtViTHybrid, self).__init__()
        
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim
        self.fusion_method = fusion_method
        
        # ViT expects 224x224 input, so we'll resize if needed
        self.vit_input_size = 224
        
        # =============== ConvNeXt Branch ===============
        print(f"Loading ConvNeXt model: {convnext_variant}")
        self.convnext = timm.create_model(
            convnext_variant,
            pretrained=pretrained,
            num_classes=0,  # Remove classification head
            global_pool='avg'
        )
        
        # Freeze early ConvNeXt layers if specified
        if freeze_convnext > 0:
            self._freeze_layers(self.convnext, freeze_convnext)
        
        # Get ConvNeXt feature dimension
        self.convnext_dim = self.convnext.num_features
        print(f"ConvNeXt output dimension: {self.convnext_dim}")
        
        # =============== ViT Branch ===============
        print(f"Loading ViT model: {vit_variant}")
        self.vit = timm.create_model(
            vit_variant,
            pretrained=pretrained,
            num_classes=0,  # Remove classification head
            global_pool='token'  # Use CLS token
        )
        
        # Freeze early ViT layers if specified
        if freeze_vit > 0:
            self._freeze_vit_layers(freeze_vit)
        
        # Get ViT feature dimension
        self.vit_dim = self.vit.embed_dim
        print(f"ViT output dimension: {self.vit_dim}")
        
        # =============== Fusion Layer ===============
        if fusion_method == "concatenate":
            self.fusion_dim = self.convnext_dim + self.vit_dim
            self.fusion = nn.Identity()
        elif fusion_method == "attention":
            self.fusion_dim = embedding_dim
            self.fusion = AttentionFusion(
                convnext_dim=self.convnext_dim,
                vit_dim=self.vit_dim,
                output_dim=self.fusion_dim
            )
        elif fusion_method == "weighted_sum":
            assert self.convnext_dim == self.vit_dim, \
                "For weighted_sum, ConvNeXt and ViT must have same dimension"
            self.fusion_dim = self.convnext_dim
            self.fusion_weights = nn.Parameter(torch.tensor([0.5, 0.5]))
            self.fusion = nn.Identity()
        else:
            raise ValueError(f"Unknown fusion method: {fusion_method}")
        
        print(f"Fusion dimension: {self.fusion_dim}")
        
        # =============== Embedding Layer (for interpretability) ===============
        self.embedding_layer = nn.Sequential(
            nn.Linear(self.fusion_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        # =============== Classification Head ===============
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout / 2),
            nn.Linear(embedding_dim // 2, num_classes)
        )
        
        print(f"Model created with {self.count_parameters():,} parameters")
    
    def _freeze_layers(self, model: nn.Module, num_layers: int):
        """Freeze first N layers of ConvNeXt"""
        layers_frozen = 0
        for name, param in model.named_parameters():
            if layers_frozen < num_layers:
                param.requires_grad = False
                layers_frozen += 1
        print(f"Frozen {layers_frozen} ConvNeXt layers")
    
    def _freeze_vit_layers(self, num_blocks: int):
        """Freeze first N transformer blocks in ViT"""
        for i, block in enumerate(self.vit.blocks):
            if i < num_blocks:
                for param in block.parameters():
                    param.requires_grad = False
        print(f"Frozen {num_blocks} ViT transformer blocks")
    
    def forward(
        self, 
        x: torch.Tensor, 
        return_embeddings: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass
        
        Args:
            x: Input images [B, 3, H, W]
            return_embeddings: If True, return intermediate features
            
        Returns:
            Dictionary containing:
                - logits: Classification logits [B, num_classes]
                - embeddings: Feature embeddings [B, embedding_dim] (if requested)
                - convnext_features: ConvNeXt features (if requested)
                - vit_features: ViT features (if requested)
        """
        # Resize input for ViT if needed (ViT requires 224x224)
        if x.shape[-1] != self.vit_input_size:
            x_vit = nn.functional.interpolate(
                x, 
                size=(self.vit_input_size, self.vit_input_size), 
                mode='bilinear', 
                align_corners=False
            )
        else:
            x_vit = x
        
        # Extract features from both branches
        convnext_features = self.convnext(x)  # [B, convnext_dim] - flexible with input size
        vit_features = self.vit(x_vit)  # [B, vit_dim] - needs 224x224
        
        # Fusion
        if self.fusion_method == "concatenate":
            fused_features = torch.cat([convnext_features, vit_features], dim=1)
        elif self.fusion_method == "attention":
            fused_features = self.fusion(convnext_features, vit_features)
        elif self.fusion_method == "weighted_sum":
            weights = torch.softmax(self.fusion_weights, dim=0)
            fused_features = (weights[0] * convnext_features + 
                            weights[1] * vit_features)
        
        # Embedding (interpretable representation)
        embeddings = self.embedding_layer(fused_features)
        
        # Classification
        logits = self.classifier(embeddings)
        
        # Prepare output
        output = {'logits': logits}
        
        if return_embeddings:
            output['embeddings'] = embeddings
            output['convnext_features'] = convnext_features
            output['vit_features'] = vit_features
            output['fused_features'] = fused_features
        
        return output
    
    def get_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        """Extract only embeddings (for clustering)"""
        with torch.no_grad():
            output = self.forward(x, return_embeddings=True)
            return output['embeddings']
    
    def count_parameters(self) -> int:
        """Count trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class AttentionFusion(nn.Module):
    """
    Attention-based fusion of ConvNeXt and ViT features
    Learns to weight different feature sources dynamically
    """
    
    def __init__(
        self, 
        convnext_dim: int, 
        vit_dim: int, 
        output_dim: int
    ):
        super(AttentionFusion, self).__init__()
        
        # Project to common dimension
        self.convnext_proj = nn.Linear(convnext_dim, output_dim)
        self.vit_proj = nn.Linear(vit_dim, output_dim)
        
        # Attention mechanism
        self.attention = nn.MultiheadAttention(
            embed_dim=output_dim,
            num_heads=8,
            dropout=0.1,
            batch_first=True
        )
        
        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(output_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU()
        )
    
    def forward(
        self, 
        convnext_features: torch.Tensor, 
        vit_features: torch.Tensor
    ) -> torch.Tensor:
        """
        Fuse features using cross-attention
        
        Args:
            convnext_features: [B, convnext_dim]
            vit_features: [B, vit_dim]
            
        Returns:
            Fused features: [B, output_dim]
        """
        # Project to common space
        conv_proj = self.convnext_proj(convnext_features).unsqueeze(1)  # [B, 1, D]
        vit_proj = self.vit_proj(vit_features).unsqueeze(1)  # [B, 1, D]
        
        # Stack for attention
        features = torch.cat([conv_proj, vit_proj], dim=1)  # [B, 2, D]
        
        # Self-attention to fuse
        attended, _ = self.attention(features, features, features)
        
        # Pool and project
        pooled = attended.mean(dim=1)  # [B, D]
        output = self.output_proj(pooled)
        
        return output


def build_model(config: Dict) -> ConvNeXtViTHybrid:
    """
    Build model from configuration
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Initialized model
    """
    model_config = config['model']
    
    model = ConvNeXtViTHybrid(
        num_classes=config['data']['num_classes'],
        convnext_variant=model_config['convnext']['variant'],
        vit_variant=model_config['vit']['variant'],
        embedding_dim=model_config['fusion']['embedding_dim'],
        fusion_method=model_config['fusion']['method'],
        dropout=model_config['fusion']['dropout'],
        pretrained=model_config['convnext']['pretrained'],
        freeze_convnext=model_config['convnext']['freeze_layers'],
        freeze_vit=model_config['vit']['freeze_layers']
    )
    
    return model


if __name__ == "__main__":
    # Test model
    print("Testing ConvNeXt-ViT Hybrid Model...")
    
    model = ConvNeXtViTHybrid(
        num_classes=29,
        embedding_dim=512,
        fusion_method="concatenate"
    )
    
    # Test forward pass
    dummy_input = torch.randn(2, 3, 224, 224)
    output = model(dummy_input, return_embeddings=True)
    
    print("\nOutput shapes:")
    for key, value in output.items():
        if isinstance(value, torch.Tensor):
            print(f"  {key}: {value.shape}")
    
    print("\nModel test successful!")
