"""
Temporal Gating Unit (TGU) Components

This module implements the TGU (Temporal Gating Unit) expert and related components
for SAG-MoE. TGU captures intra-variable temporal dynamics through lightweight
gating mechanisms with channel independence.

Components:
- SpatialGatingUnit: Core gating mechanism
- TGUAttention: Gated temporal attention
- FeedForward: Position-wise FFN
- TGULayer: Complete TGU layer with residual connections
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialGatingUnit(nn.Module):
    """
    Spatial Gating Unit (SGU)
    
    Core gating mechanism for TGU. Applies data-dependent gating to modulate
    features on a per-variable basis, maintaining channel independence.
    
    Architecture:
        Input [B, N, D] → Split → [u, v] each [B, N, D/2]
        → v: LayerNorm → Conv1d → Gate
        → Output: u ⊙ Gate
    """
    
    def __init__(self, d_model):
        """
        Args:
            d_model (int): Input dimension (will be split into two halves)
        """
        super(SpatialGatingUnit, self).__init__()
        self.norm = nn.LayerNorm(d_model // 2)
        
        # Use 1D convolution (kernel_size=1) for per-variable gating
        # Maintains channel independence for scalability
        self.spatial_proj = nn.Conv1d(d_model // 2, d_model // 2, kernel_size=1)
      
        # Initialize for stable training
        nn.init.normal_(self.spatial_proj.weight, std=0.02)
        nn.init.ones_(self.spatial_proj.bias)
      
    def forward(self, x):
        """
        Forward pass of Spatial Gating Unit.
        
        Args:
            x (Tensor): Input features [B, N, D]
            
        Returns:
            Tensor: Gated features [B, N, D/2]
        """
        # Split into content (u) and modulation (v) pathways
        u, v = torch.chunk(x, 2, dim=-1)
        
        # Normalize modulation pathway
        v = self.norm(v)
        
        # Apply spatial projection on variable dimension
        v = v.transpose(-1, -2)  # [B, D/2, N]
        v = self.spatial_proj(v)  # [B, D/2, N]
        v = v.transpose(-1, -2)  # [B, N, D/2]
        
        # Gate operation: element-wise multiplication
        return u * v


class TGUAttention(nn.Module):
    """
    Temporal Gating Unit (TGU) Attention
    
    Replaces traditional self-attention with gated temporal modeling.
    Uses SGU for data-dependent, per-variable feature modulation.
    
    Architecture:
        Input → Expand → GELU → SGU → Project → Dropout → Output
        
    Complexity: O(ND²) - linear in number of variables N
    """
    
    def __init__(self, d_model, expansion_factor=4, dropout=0.1):
        """
        Args:
            d_model (int): Model dimension
            expansion_factor (int): Feature expansion ratio (default: 4)
            dropout (float): Dropout rate
        """
        super(TGUAttention, self).__init__()
        self.d_model = d_model
      
        # Expand dimension for richer gating
        hidden_dim = d_model * expansion_factor
        self.proj_in = nn.Linear(d_model, hidden_dim)
      
        # Spatial gating unit (core of TGU)
        self.sgu = SpatialGatingUnit(hidden_dim)
      
        # Project back to original dimension
        self.proj_out = nn.Linear(hidden_dim // 2, d_model)
      
        self.dropout = nn.Dropout(dropout)
        self.activation = F.gelu
      
    def forward(self, queries, keys, values, attn_mask=None, tau=None, delta=None):
        """
        Forward pass maintaining attention-like interface.
        
        Args:
            queries (Tensor): Input features [B, N, D]
            keys, values: Not used (for interface compatibility)
            attn_mask, tau, delta: Not used (for interface compatibility)
            
        Returns:
            output (Tensor): Gated features [B, N, D]
            attentions: None (TGU doesn't produce attention weights)
        """
        # Use queries as input, ignore keys/values
        x = queries  # [B, N, D]
      
        # Feature expansion with GELU activation
        x = self.activation(self.proj_in(x))  # [B, N, 4D]
      
        # Apply spatial gating unit
        x = self.sgu(x)  # [B, N, 2D]
      
        # Project to output dimension
        x = self.proj_out(x)  # [B, N, D]
      
        # Apply dropout for regularization
        x = self.dropout(x)
      
        # Return output and None for interface compatibility
        return x, None


class FeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network
    
    Standard FFN as used in Transformer architectures, adapted for
    variable-centric processing.
    
    Architecture:
        Input → Conv1d(D→D_ff) → Activation → Dropout → Conv1d(D_ff→D) → Dropout
    """
    
    def __init__(self, d_model, d_ff, dropout=0.1, activation='gelu'):
        """
        Args:
            d_model (int): Input/output dimension
            d_ff (int): Hidden layer dimension
            dropout (float): Dropout rate
            activation (str): Activation function ('relu' or 'gelu')
        """
        super(FeedForward, self).__init__()
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu
      
    def forward(self, x):
        """
        Args:
            x (Tensor): Input features [B, N, D]
            
        Returns:
            Tensor: Output features [B, N, D]
        """
        # Transpose for 1D convolution over variable dimension
        x = x.transpose(-1, -2)  # [B, D, N]
        x = self.dropout(self.activation(self.conv1(x)))  # [B, D_ff, N]
        x = self.dropout(self.conv2(x))  # [B, D, N]
        x = x.transpose(-1, -2)  # [B, N, D]
        return x


class TGULayer(nn.Module):
    """
    Complete TGU (Temporal Gating Unit) Layer
    
    Combines TGU attention and feed-forward network with residual connections
    and layer normalization. This is the TGU expert used in SAG-MoE.
    
    Architecture:
        Input → TGU Attention + Residual → LayerNorm
              → FFN + Residual → LayerNorm → Output
              
    Complexity: O(ND²) per layer
    """
    
    def __init__(self, d_model, seq_len, d_ff=None, dropout=0.1, activation="gelu"):
        """
        Args:
            d_model (int): Model dimension
            seq_len (int): Sequence length (not actively used, for compatibility)
            d_ff (int): FFN hidden dimension (default: 4× d_model)
            dropout (float): Dropout rate
            activation (str): Activation function
        """
        super(TGULayer, self).__init__()
        d_ff = d_ff or 4 * d_model
      
        # TGU attention module
        self.tgu_attention = TGUAttention(d_model, expansion_factor=4, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
      
        # Feed-forward network
        self.feed_forward = FeedForward(d_model, d_ff, dropout, activation)
        self.norm2 = nn.LayerNorm(d_model)
      
        self.dropout = nn.Dropout(dropout)
      
    def forward(self, x, attn_mask=None, tau=None, delta=None):
        """
        Forward pass of TGU layer.
        
        Args:
            x (Tensor): Input features [B, N, D]
            attn_mask, tau, delta: Not used (for interface compatibility)
            
        Returns:
            output (Tensor): Processed features [B, N, D]
            attentions: None
        """
        # Sublayer 1: TGU attention with residual connection
        new_x, _ = self.tgu_attention(x, x, x, attn_mask, tau, delta)
        x = x + self.dropout(new_x)
        x = self.norm1(x)
      
        # Sublayer 2: Feed-forward network with residual connection
        y = self.feed_forward(x)
        x = x + self.dropout(y)
        x = self.norm2(x)
      
        return x, None

