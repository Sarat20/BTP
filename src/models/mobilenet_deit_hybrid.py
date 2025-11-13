"""
MobileNetV3 + DeiT-Tiny Hybrid Model for Interpretable Gesture Recognition
Combines lightweight MobileNetV3 and efficient DeiT (Data-efficient Image Transformer)
"""

import torch
import torch.nn as nn
import timm
from typing import Dict, Optional, Tuple


class MobileNetDeiTHybrid(nn.Module):
    """
    Hybrid model combining MobileNetV3 and DeiT-Tiny
    
    Architecture:
    1. MobileNetV3: Efficient mobile CNN for local features
    2. DeiT-Tiny: Compact transformer for global context
    3. Fusion Layer: Combines both representations
    4. Embedding Layer: Creates interpretable feature space
    5. Classification Head: Final predictions
    """
    
    def __init__(
        self,
        num_classes: int,
        mobilenet_variant: str = "mobilenetv3_large_100",
        deit_variant: str = "deit_tiny_patch16_224",
        embedding_dim: int = 512,
        fusion_method: str = "concatenate",
        dropout: float = 0.3,
        pretrained: bool = True,
        freeze_mobilenet: int = 0,
        freeze_deit: int = 0
    ):
        super(MobileNetDeiTHybrid, self).__init__()
        
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim
        self.fusion_method = fusion_method
        
        # DeiT expects 224x224 input, so we'll resize if needed
        self.deit_input_size = 224
        
        # =============== MobileNetV3 Branch ===============
        print(f"Loading MobileNetV3 model: {mobilenet_variant}")
        self.mobilenet = timm.create_model(
            mobilenet_variant,
            pretrained=pretrained,
            num_classes=0,  # Remove classification head
            global_pool='avg'
        )
        
        # Freeze early MobileNet layers if specified
        if freeze_mobilenet > 0:
            self._freeze_layers(self.mobilenet, freeze_mobilenet)
        
        # Get MobileNet feature dimension by forward pass
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, 128, 128)
            dummy_output = self.mobilenet(dummy_input)
            self.mobilenet_dim = dummy_output.shape[1]
        print(f"MobileNetV3 output dimension: {self.mobilenet_dim}")
        
        # =============== DeiT Branch ===============
        print(f"Loading DeiT model: {deit_variant}")
        self.deit = timm.create_model(
            deit_variant,
            pretrained=pretrained,
            num_classes=0,  # Remove classification head
            global_pool='token'  # Use CLS token
        )
        
        # Freeze early DeiT layers if specified
        if freeze_deit > 0:
            self._freeze_deit_layers(freeze_deit)
        
        # Get DeiT feature dimension
        self.deit_dim = self.deit.embed_dim
        print(f"DeiT output dimension: {self.deit_dim}")
        
        # =============== Fusion Layer ===============
        if fusion_method == "concatenate":
            self.fusion_dim = self.mobilenet_dim + self.deit_dim
            self.fusion = nn.Identity()
        elif fusion_method == "attention":
            self.fusion_dim = embedding_dim
            self.fusion = AttentionFusion(
                mobilenet_dim=self.mobilenet_dim,
                deit_dim=self.deit_dim,
                output_dim=self.fusion_dim
            )
        elif fusion_method == "weighted_sum":
            assert self.mobilenet_dim == self.deit_dim, \
                "For weighted_sum, MobileNet and DeiT must have same dimension"
            self.fusion_dim = self.mobilenet_dim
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
        """Freeze first N layers of MobileNet"""
        layers_frozen = 0
        for name, param in model.named_parameters():
            if layers_frozen < num_layers:
                param.requires_grad = False
                layers_frozen += 1
        print(f"Frozen {layers_frozen} MobileNetV3 layers")
    
    def _freeze_deit_layers(self, num_blocks: int):
        """Freeze first N transformer blocks in DeiT"""
        for i, block in enumerate(self.deit.blocks):
            if i < num_blocks:
                for param in block.parameters():
                    param.requires_grad = False
        print(f"Frozen {num_blocks} DeiT transformer blocks")
    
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
                - mobilenet_features: MobileNet features (if requested)
                - deit_features: DeiT features (if requested)
        """
        # Resize input for DeiT if needed (DeiT requires 224x224)
        if x.shape[-1] != self.deit_input_size:
            x_deit = nn.functional.interpolate(
                x, 
                size=(self.deit_input_size, self.deit_input_size), 
                mode='bilinear', 
                align_corners=False
            )
        else:
            x_deit = x
        
        # Extract features from both branches
        mobilenet_features = self.mobilenet(x)  # [B, mobilenet_dim] - flexible with input size
        deit_features = self.deit(x_deit)  # [B, deit_dim] - needs 224x224
        
        # Fusion
        if self.fusion_method == "concatenate":
            fused_features = torch.cat([mobilenet_features, deit_features], dim=1)
        elif self.fusion_method == "attention":
            fused_features = self.fusion(mobilenet_features, deit_features)
        elif self.fusion_method == "weighted_sum":
            weights = torch.softmax(self.fusion_weights, dim=0)
            fused_features = (weights[0] * mobilenet_features + 
                            weights[1] * deit_features)
        
        # Embedding (interpretable representation)
        embeddings = self.embedding_layer(fused_features)
        
        # Classification
        logits = self.classifier(embeddings)
        
        # Prepare output
        output = {'logits': logits}
        
        if return_embeddings:
            output['embeddings'] = embeddings
            output['mobilenet_features'] = mobilenet_features
            output['deit_features'] = deit_features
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
    Attention-based fusion of MobileNet and DeiT features
    Learns to weight different feature sources dynamically
    """
    
    def __init__(
        self, 
        mobilenet_dim: int, 
        deit_dim: int, 
        output_dim: int
    ):
        super(AttentionFusion, self).__init__()
        
        # Project to common dimension
        self.mobilenet_proj = nn.Linear(mobilenet_dim, output_dim)
        self.deit_proj = nn.Linear(deit_dim, output_dim)
        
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
        mobilenet_features: torch.Tensor, 
        deit_features: torch.Tensor
    ) -> torch.Tensor:
        """
        Fuse features using cross-attention
        
        Args:
            mobilenet_features: [B, mobilenet_dim]
            deit_features: [B, deit_dim]
            
        Returns:
            Fused features: [B, output_dim]
        """
        # Project to common space
        mobile_proj = self.mobilenet_proj(mobilenet_features).unsqueeze(1)  # [B, 1, D]
        deit_proj = self.deit_proj(deit_features).unsqueeze(1)  # [B, 1, D]
        
        # Stack for attention
        features = torch.cat([mobile_proj, deit_proj], dim=1)  # [B, 2, D]
        
        # Self-attention to fuse
        attended, _ = self.attention(features, features, features)
        
        # Pool and project
        pooled = attended.mean(dim=1)  # [B, D]
        output = self.output_proj(pooled)
        
        return output


def build_mobilenet_deit_model(config: Dict) -> MobileNetDeiTHybrid:
    """
    Build MobileNet-DeiT model from configuration
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Initialized model
    """
    model_config = config['model']
    
    model = MobileNetDeiTHybrid(
        num_classes=config['data']['num_classes'],
        mobilenet_variant=model_config['mobilenet']['variant'],
        deit_variant=model_config['deit']['variant'],
        embedding_dim=model_config['fusion']['embedding_dim'],
        fusion_method=model_config['fusion']['method'],
        dropout=model_config['fusion']['dropout'],
        pretrained=model_config['mobilenet']['pretrained'],
        freeze_mobilenet=model_config['mobilenet']['freeze_layers'],
        freeze_deit=model_config['deit']['freeze_layers']
    )
    
    return model


if __name__ == "__main__":
    # Test model
    print("Testing MobileNet-DeiT Hybrid Model...")
    
    model = MobileNetDeiTHybrid(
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
