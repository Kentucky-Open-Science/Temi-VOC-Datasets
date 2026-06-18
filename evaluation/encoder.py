"""
Shared Transformer Encoder (E_theta) for Smell-JEPA.
Processes variable-length 1D sensor crops into fixed-size (B, d) embeddings.
"""

import torch
import torch.nn as nn


class SmellEncoder(nn.Module):
    """
    Shared Transformer encoder for smell sensor crops.
    
    Architecture:
        Input: (B, k) scalar sensor values + (B, k) sensor indices
        -> Feature Projection: Linear(1, d)
        -> Learned Positional Embedding: Embedding(15, d)
        -> Add: X_proj + X_pos
        -> Transformer Encoder (n_layers, d_model=d, nhead=n_heads)
        -> Mean Pool over sequence dim -> (B, d)
    
    Args:
        d: Hidden/latent dimension.
        n_layers: Number of Transformer encoder layers.
        n_heads: Number of attention heads (must divide d evenly).
        dropout: Dropout rate.
    """
    
    def __init__(self, d=128, n_layers=3, n_heads=8, dropout=0.1):
        super().__init__()
        
        assert d % n_heads == 0, f"d ({d}) must be divisible by n_heads ({n_heads})"
        
        self.d = d
        
        # Feature projection: scalar value -> d-dimensional vector
        self.feature_proj = nn.Linear(1, d)
        
        # Learned positional embedding for 15 sensor channels
        self.pos_embedding = nn.Embedding(15, d)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=n_heads,
            dropout=dropout,
            batch_first=True,
            norm_first=True,  # Pre-LN for better training stability
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        
    def forward(self, x_values, x_indices):
        """
        Args:
            x_values: (B, k) — scalar sensor values for the crop.
            x_indices: (B, k) — long tensor of sensor indices [0..14].
        
        Returns:
            (B, d) — mean-pooled embedding.
        """
        B, k = x_values.shape
        
        # Project scalar values to d dimensions: (B, k) -> (B, k, 1) -> (B, k, d)
        x_proj = self.feature_proj(x_values.unsqueeze(-1))
        
        # Get positional embeddings from sensor indices: (B, k) -> (B, k, d)
        x_pos = self.pos_embedding(x_indices)
        
        # Combine: add projected values and positional embeddings
        x_combined = x_proj + x_pos
        
        # Pass through Transformer encoder: (B, k, d) -> (B, k, d)
        x_encoded = self.transformer(x_combined)
        
        # Mean pool over sequence dimension: (B, k, d) -> (B, d)
        z = x_encoded.mean(dim=1)
        
        return z
