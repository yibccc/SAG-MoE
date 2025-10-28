"""
SAG-MoE: Statistics-Aware Gating Mixture-of-Experts
for Multivariate Time Series Forecasting

This module implements the complete SAG-MoE model as described in:
"SAG-MoE: Statistics-Guided Expert Weighting for Multivariate Time Series Forecasting"
Published in Neurocomputing, 2025

Authors: Bin Xiao, Zhou Yang, Xianjie He, Min Wang, Xinyi Zhang, Shengtong Hu, Yanxue Wu
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.Embed import DataEmbedding_inverted
import numpy as np
import math


class StatisticsAwareGating(nn.Module):
    """
    Statistics-Aware Gating (SAG) Module
    
    Computes adaptive expert weights based on interpretable statistical proxies:
    1. Cross-variable dependency proxy (f_corr): Group-signal lagged correlation
    2. Temporal structure proxy (f_spec): Median spectral entropy  
    3. Prediction ratio (P/L): Task difficulty indicator
    
    The SAG module routes between two experts (TGU and CFAA) based on these statistics,
    providing transparent and data-driven decision-making.
    """
    
    def __init__(self, d_model):
        """
        Args:
            d_model (int): Hidden feature dimension
        """
        super(StatisticsAwareGating, self).__init__()
        self.d_model = d_model
        
        # Lightweight gating network: processes 3 statistical features
        self.gating_network = nn.Sequential(
            nn.LayerNorm(3),  # Normalize statistical features
            nn.Linear(3, d_model // 4),
            nn.ReLU(),
            nn.Linear(d_model // 4, 2)  # Output: [g_tgu, g_cfaa]
        )
    
    def compute_lightweight_correlation_proxy(self, x_orig):
        """
        Compute cross-variable dependency proxy using simplified correlation.
        
        Args:
            x_orig (Tensor): Original input time series [B, L, N]
            
        Returns:
            f_corr (Tensor): Correlation proxy [B]
        """
        B, L, N = x_orig.shape
        
        if N < 2:
            return torch.zeros(B, device=x_orig.device)
        
        # Z-score normalization
        x_mean = x_orig.mean(dim=1, keepdim=True)  # [B, 1, N]
        x_std = x_orig.std(dim=1, keepdim=True) + 1e-8  # [B, 1, N]
        x_norm = (x_orig - x_mean) / x_std  # [B, L, N]
        
        # Compute pairwise correlations (simplified, no lag for efficiency)
        correlations = []
        for i in range(min(N, 10)):  # Limit for computational efficiency
            for j in range(i+1, min(N, 10)):
                # Simple dot-product correlation
                corr = (x_norm[:, :, i] * x_norm[:, :, j]).mean(dim=1)  # [B]
                correlations.append(torch.abs(corr))
        
        if correlations:
            f_corr = torch.stack(correlations, dim=1).mean(dim=1)  # [B]
        else:
            f_corr = torch.zeros(B, device=x_orig.device)
        
        return f_corr
    
    def compute_lightweight_temporal_proxy(self, x_orig):
        """
        Compute temporal structure proxy using first-order difference variance.
        
        Note: This is a lightweight alternative to spectral entropy for efficiency.
        
        Args:
            x_orig (Tensor): Original input time series [B, L, N]
            
        Returns:
            f_temp (Tensor): Temporal structure proxy [B]
        """
        B, L, N = x_orig.shape
        
        temporal_features = []
        
        # Compute temporal complexity for each variable
        for i in range(N):
            x_var = x_orig[:, :, i]  # [B, L]
            
            # Use first-order difference variance as temporal complexity proxy
            if L > 1:
                diff = x_var[:, 1:] - x_var[:, :-1]  # [B, L-1]
                temporal_complexity = diff.var(dim=1)  # [B]
            else:
                temporal_complexity = torch.zeros(B, device=x_orig.device)
            
            temporal_features.append(temporal_complexity)
        
        # Use median for robust aggregation across variables
        temporal_tensor = torch.stack(temporal_features, dim=1)  # [B, N]
        f_temp = torch.median(temporal_tensor, dim=1)[0]  # [B]
        
        return f_temp
    
    def forward(self, x_orig, x_emb, pred_len, seq_len):
        """
        Forward pass of Statistics-Aware Gating.
        
        Args:
            x_orig (Tensor): Original input time series [B, L, N]
            x_emb (Tensor): Embedded features [B, N, D] (for fallback)
            pred_len (int): Prediction horizon length (P)
            seq_len (int): Lookback window length (L)
            
        Returns:
            g_tgu (Tensor): TGU expert weight [B]
            g_cfaa (Tensor): CFAA expert weight [B]
        """
        B = x_orig.shape[0]
        
        # Compute statistical proxies
        f_corr = self.compute_lightweight_correlation_proxy(x_orig)  # [B]
        f_temp = self.compute_lightweight_temporal_proxy(x_orig)  # [B]
        
        # Prediction ratio (task difficulty)
        len_ratio = torch.full((B,), pred_len / seq_len, device=x_orig.device)  # [B]
        
        # Concatenate statistical features
        stats_features = torch.stack([f_corr, f_temp, len_ratio], dim=1)  # [B, 3]
        
        # Generate expert weights via gating network
        logits = self.gating_network(stats_features)  # [B, 2]
        weights = F.softmax(logits, dim=-1)  # [B, 2] - normalized weights
        
        return weights[:, 0], weights[:, 1]  # g_tgu, g_cfaa


class ChannelAttention(nn.Module):
    """
    Channel Attention Module
    
    Identifies salient feature channels through global pooling and bottleneck MLP.
    Part of the CFAA (Cross-Variable Feature Aggregation Attention) expert.
    """
    
    def __init__(self, channel, reduction=16):
        """
        Args:
            channel (int): Number of feature channels (D)
            reduction (int): Bottleneck reduction ratio
        """
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        # Shared MLP with bottleneck
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False)
        )
    
    def forward(self, x):
        """
        Args:
            x (Tensor): Input features [B, C, H, W]
            
        Returns:
            Channel attention weights [B, C, 1, 1]
        """
        avg_out = self.fc(self.avg_pool(x).squeeze(-1).squeeze(-1))
        max_out = self.fc(self.max_pool(x).squeeze(-1).squeeze(-1))
        out = avg_out + max_out
        return torch.sigmoid(out).unsqueeze(-1).unsqueeze(-1)


class SpatialAttention(nn.Module):
    """
    Spatial Attention Module
    
    Identifies important variables through channel-wise statistics and lightweight convolution.
    Part of the CFAA (Cross-Variable Feature Aggregation Attention) expert.
    """
    
    def __init__(self, kernel_size=7):
        """
        Args:
            kernel_size (int): Convolution kernel size for local variable interactions
        """
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, 
                              padding=kernel_size//2, bias=False)
    
    def forward(self, x):
        """
        Args:
            x (Tensor): Input features [B, C, H, W]
            
        Returns:
            Spatial attention weights [B, 1, H, W]
        """
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv(x)
        return torch.sigmoid(x)


class CFAA(nn.Module):
    """
    Cross-Variable Feature Aggregation Attention (CFAA) Expert
    
    Hierarchical attention mechanism for modeling inter-variable interactions:
    1. Feature Dimension Attention: Identifies important feature channels
    2. Variable Position Attention: Identifies important variables
    
    Achieves linear complexity O(ND^2) by avoiding quadratic N^2 interactions.
    """
    
    def __init__(self, d_model, reduction_ratio=16, spatial_kernel_size=7):
        """
        Args:
            d_model (int): Hidden feature dimension (D)
            reduction_ratio (int): Channel attention bottleneck ratio
            spatial_kernel_size (int): Kernel size for spatial convolution
        """
        super(CFAA, self).__init__()
        self.d_model = d_model
        
        # Stage 1: Feature dimension attention
        self.channel_attention = ChannelAttention(d_model, reduction_ratio)
        
        # Stage 2: Variable position attention
        self.spatial_attention = SpatialAttention(kernel_size=spatial_kernel_size)
        
        # Input/output projections
        self.input_proj = nn.Linear(d_model, d_model)
        self.output_proj = nn.Linear(d_model, d_model)
    
    def forward(self, x, attn_mask=None):
        """
        Forward pass of CFAA expert.
        
        Args:
            x (Tensor): Variable-centric features [B, N, D]
            attn_mask: Attention mask (not used in current implementation)
            
        Returns:
            output (Tensor): Refined features [B, N, D]
            attentions: None (for interface compatibility)
        """
        # x: [B, N, D] - variable-centric representation
        b, n, d = x.shape
        
        # Project input
        x_proj = self.input_proj(x)
        
        # Reshape for hierarchical attention: [B, D, N, 1]
        # Treat variables as spatial dimension
        x_reshaped = x_proj.transpose(1, 2).unsqueeze(-1)  # [B, D, N, 1]
        
        # Stage 1: Channel attention (feature dimension)
        channel_weights = self.channel_attention(x_reshaped)
        channel_enhanced = channel_weights * x_reshaped
        
        # Stage 2: Spatial attention (variable position)
        spatial_weights = self.spatial_attention(channel_enhanced)
        spatial_enhanced = spatial_weights * channel_enhanced
        
        # Reshape back to variable-centric format: [B, N, D]
        output = spatial_enhanced.squeeze(-1).transpose(1, 2)
        
        # Project output
        output = self.output_proj(output)
        
        return output, None


class SpatialGatingUnit(nn.Module):
    """
    Spatial Gating Unit (SGU)
    
    Core component of the TGU expert. Applies data-dependent gating
    to modulate temporal features on a per-variable basis.
    """
    
    def __init__(self, d_model):
        """
        Args:
            d_model (int): Input dimension (will be split into two halves)
        """
        super(SpatialGatingUnit, self).__init__()
        self.norm = nn.LayerNorm(d_model // 2)
        
        # 1D convolution for per-variable gating (kernel_size=1 for channel-independence)
        self.spatial_proj = nn.Conv1d(d_model // 2, d_model // 2, kernel_size=1)
        
        # Initialize for stable training
        nn.init.normal_(self.spatial_proj.weight, std=0.02)
        nn.init.ones_(self.spatial_proj.bias)
    
    def forward(self, x):
        """
        Args:
            x (Tensor): Input features [B, N, D]
            
        Returns:
            Gated features [B, N, D/2]
        """
        # Split features into content (u) and modulation (v) pathways
        u, v = torch.chunk(x, 2, dim=-1)  # Each: [B, N, D/2]
        
        # Normalize modulation pathway
        v = self.norm(v)
        
        # Apply per-variable spatial projection
        v = v.transpose(-1, -2)  # [B, D/2, N]
        v = self.spatial_proj(v)  # [B, D/2, N]
        v = v.transpose(-1, -2)  # [B, N, D/2]
        
        # Gate content with modulation
        return u * v


class TGUAttention(nn.Module):
    """
    Temporal Gating Unit (TGU) Attention
    
    Implements gated temporal modeling with:
    - Feature expansion and split
    - Per-variable gating via SGU
    - Residual connections for stable training
    
    Part of the TGU (Temporal Gating Unit) expert.
    """
    
    def __init__(self, d_model, expansion_factor=4, dropout=0.1):
        """
        Args:
            d_model (int): Model dimension
            expansion_factor (int): Expansion ratio for gating
            dropout (float): Dropout rate
        """
        super(TGUAttention, self).__init__()
        self.d_model = d_model
        
        # Expand dimension for richer representations
        hidden_dim = d_model * expansion_factor
        self.proj_in = nn.Linear(d_model, hidden_dim)
        
        # Spatial Gating Unit for per-variable modulation
        self.sgu = SpatialGatingUnit(hidden_dim)
        
        # Project back to original dimension
        self.proj_out = nn.Linear(hidden_dim // 2, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.activation = F.gelu
    
    def forward(self, queries, keys, values, attn_mask=None, tau=None, delta=None):
        """
        Forward pass maintaining attention-like interface.
        
        Args:
            queries (Tensor): Query features [B, N, D] (used as input)
            keys, values: Unused (for interface compatibility)
            attn_mask, tau, delta: Unused (for interface compatibility)
            
        Returns:
            output (Tensor): Gated features [B, N, D]
            attentions: None
        """
        x = queries  # [B, N, D]
        
        # Feature expansion with activation
        x = self.activation(self.proj_in(x))  # [B, N, 4D]
        
        # Spatial gating (per-variable)
        x = self.sgu(x)  # [B, N, 2D]
        
        # Project to output dimension
        x = self.proj_out(x)  # [B, N, D]
        
        # Dropout for regularization
        x = self.dropout(x)
        
        return x, None


class FeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network
    
    Standard FFN as used in Transformer architectures, adapted for
    variable-centric processing.
    """
    
    def __init__(self, d_model, d_ff, dropout=0.1, activation='gelu'):
        """
        Args:
            d_model (int): Input/output dimension
            d_ff (int): Hidden dimension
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
            Output features [B, N, D]
        """
        x = x.transpose(-1, -2)  # [B, D, N]
        x = self.dropout(self.activation(self.conv1(x)))  # [B, D_ff, N]
        x = self.dropout(self.conv2(x))  # [B, D, N]
        x = x.transpose(-1, -2)  # [B, N, D]
        return x


class TAGU(nn.Module):
    """
    Temporal-Aware Gating Unit (TGU) Expert
    
    Captures intra-variable temporal dynamics through:
    - TSG attention for data-dependent gating
    - Feed-forward network for feature transformation
    - Residual connections and layer normalization
    
    Operates in a channel-independent manner (per-variable processing)
    to achieve linear complexity O(ND^2).
    """
    
    def __init__(self, d_model, seq_len, d_ff=None, dropout=0.1, activation="gelu"):
        """
        Args:
            d_model (int): Model dimension
            seq_len (int): Sequence length (not actively used, for compatibility)
            d_ff (int): FFN dimension (default: 4× d_model)
            dropout (float): Dropout rate
            activation (str): Activation function
        """
        super(TAGU, self).__init__()
        self.d_model = d_model
        d_ff = d_ff or 4 * d_model
        
        # TGU attention mechanism
        self.tgu_attention = TGUAttention(d_model, expansion_factor=4, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        
        # Feed-forward network
        self.feed_forward = FeedForward(d_model, d_ff, dropout, activation)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, attn_mask=None):
        """
        Forward pass of TGU expert.
        
        Args:
            x (Tensor): Variable-centric input features [B, N, D]
            attn_mask: Attention mask (not used)
            
        Returns:
            output (Tensor): Processed features [B, N, D]
            attentions: None
        """
        # TGU attention sublayer with residual connection
        tgu_output, _ = self.tgu_attention(x, x, x, attn_mask, None, None)
        x = x + self.dropout(tgu_output)
        x = self.norm1(x)
        
        # Feed-forward sublayer with residual connection
        ffn_output = self.feed_forward(x)
        x = x + self.dropout(ffn_output)
        x = self.norm2(x)
        
        return x, None


class SAGMoELayer(nn.Module):
    """
    SAG-MoE Layer
    
    A single layer of the SAG-MoE framework that:
    1. Computes TGU expert output (temporal modeling)
    2. Computes CFAA expert output (cross-variable modeling)
    3. Computes SAG weights based on input statistics
    4. Adaptively fuses expert outputs based on SAG weights
    
    This implements Equation (2) from the paper:
        Y_mixed = g_tgu ⊙ Y_TGU + g_cfaa ⊙ Y_CFAA
        X^(l) = LayerNorm(X^(l-1) + Y_mixed)
    """
    
    def __init__(self, d_model, seq_len, pred_len, d_ff=None, dropout=0.1, activation="gelu"):
        """
        Args:
            d_model (int): Model dimension (D)
            seq_len (int): Lookback window length (L)
            pred_len (int): Prediction horizon (P)
            d_ff (int): FFN dimension
            dropout (float): Dropout rate
            activation (str): Activation function
        """
        super(SAGMoELayer, self).__init__()
        d_ff = d_ff or 4 * d_model
        
        # Expert 1: TGU (Temporal Gating Unit)
        self.tgu_expert = TAGU(d_model, seq_len, d_ff, dropout, activation)
        
        # Expert 2: CFAA (Cross-Variable Feature Aggregation Attention)
        self.cfaa_expert = CFAA(d_model)
        
        # SAG (Statistics-Aware Gating) dispatcher
        self.sag = StatisticsAwareGating(d_model)
        
        # Layer normalization for fusion
        self.norm1 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
        self.seq_len = seq_len
        self.pred_len = pred_len
    
    def forward(self, x, attn_mask=None, tau=None, delta=None):
        """
        Forward pass of SAG-MoE layer.
        
        Args:
            x (Tensor): Variable-centric input [B, N, D]
            attn_mask, tau, delta: Not used (for interface compatibility)
            
        Returns:
            output (Tensor): Processed features [B, N, D]
            attentions: None
        """
        # Compute expert weights via SAG
        g_tgu, g_cfaa = self.sag(x, x, self.pred_len, self.seq_len)  # [B], [B]
        
        # Process through both experts in parallel
        Y_TGU, _ = self.tgu_expert(x, attn_mask)  # [B, N, D]
        Y_CFAA, _ = self.cfaa_expert(x, attn_mask)  # [B, N, D]
        
        # Adaptive fusion with broadcasting
        # g_tgu: [B] → [B, 1, 1] for broadcasting over [B, N, D]
        Y_mixed = (g_tgu.unsqueeze(-1).unsqueeze(-1) * Y_TGU + 
                   g_cfaa.unsqueeze(-1).unsqueeze(-1) * Y_CFAA)
        
        # Residual connection and layer normalization
        output = x + self.dropout(Y_mixed)
        output = self.norm1(output)
        
        return output, None


class Encoder(nn.Module):
    """
    Encoder: Stack of SAG-MoE Layers
    
    Stacks E_layers SAG-MoE layers with optional final layer normalization.
    """
    
    def __init__(self, attn_layers, norm_layer=None):
        """
        Args:
            attn_layers (list): List of SAG-MoE layers
            norm_layer: Optional final normalization layer
        """
        super(Encoder, self).__init__()
        self.attn_layers = nn.ModuleList(attn_layers)
        self.norm = norm_layer

    def forward(self, x, attn_mask=None, tau=None, delta=None):
        """
        Forward pass through layer stack.
        
        Args:
            x (Tensor): Input features [B, N, D]
            
        Returns:
            x (Tensor): Encoded features [B, N, D]
            attns (list): Attention weights (all None for SAG-MoE)
        """
        attns = []
        for layer in self.attn_layers:
            x, attn = layer(x, attn_mask, tau, delta)
            attns.append(attn)

        if self.norm is not None:
            x = self.norm(x)

        return x, attns


class Model(nn.Module):
    """
    SAG-MoE: Statistics-Aware Gating Mixture-of-Experts
    
    Main model class for multivariate time series forecasting.
    
    Architecture:
        Input: X_orig ∈ ℝ^(B×L×N)
        1. Variable-Centric Embedding: X_orig → X^(0) ∈ ℝ^(B×N×D)
        2. SAG-MoE Layer Stack: X^(0) → X^(E_layers)
        3. Prediction Head: X^(E_layers) → Y_pred ∈ ℝ^(B×P×N)
        
    Complexity: O(E_layers × ND^2 + NL log L) = O(N(L+P)) when D, E_layers are fixed
    """
    
    def __init__(self, configs):
        """
        Args:
            configs: Configuration object with attributes:
                - seq_len (int): Lookback window length (L)
                - pred_len (int): Prediction horizon (P)
                - d_model (int): Hidden dimension (D)
                - e_layers (int): Number of SAG-MoE layers
                - enc_in (int): Number of input variables (N)
                - dropout (float): Dropout rate
                - embed (str): Embedding type
                - freq (str): Time frequency
                - output_attention (bool): Whether to output attention
                - use_norm (bool): Whether to normalize data
        """
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.output_attention = configs.output_attention
        self.use_norm = configs.use_norm

        # Variable-centric embedding layer
        # Transforms [B, L, N] → [B, N, D] by treating each variable as a token
        self.enc_embedding = DataEmbedding_inverted(
            configs.seq_len, 
            configs.d_model, 
            configs.embed, 
            configs.freq,
            configs.dropout
        )
    
        # SAG-MoE layer stack (E_layers)
        self.encoder = Encoder(
            [
                SAGMoELayer(
                    configs.d_model,
                    configs.seq_len,
                    configs.pred_len,
                    d_ff=getattr(configs, 'd_ff', None),
                    dropout=configs.dropout,
                    activation=getattr(configs, 'activation', 'gelu')
                ) for _ in range(configs.e_layers)
            ],
            norm_layer=nn.LayerNorm(configs.d_model)
        )
    
        # Prediction head: projects from D to P
        self.projector = nn.Linear(configs.d_model, configs.pred_len, bias=True)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec, dataset_name=None):
        """
        Forecasting forward pass with normalization.
        
        Args:
            x_enc (Tensor): Input sequence [B, L, N]
            x_mark_enc (Tensor): Time features for input
            x_dec, x_mark_dec: Decoder inputs (not used in SAG-MoE)
            dataset_name: Optional dataset identifier
            
        Returns:
            dec_out (Tensor): Predictions [B, P, N]
        """
        # Normalization (z-score)
        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc /= stdev

        _, _, N = x_enc.shape  # B, L, N
        B = x_enc.shape[0]
    
        # Variable-centric embedding: [B, L, N] → [B, N, D]
        enc_out = self.enc_embedding(x_enc, x_mark_enc)  # [B, N, D]
        
        # SAG-MoE layer stack processing
        enc_out, attns = self.encoder(enc_out, attn_mask=None)  # [B, N, D]

        # Project to prediction horizon: [B, N, D] → [B, N, P] → [B, P, N]
        dec_out = self.projector(enc_out).permute(0, 2, 1)[:, :, :N]  # [B, P, N]

        # De-normalization
        if self.use_norm:
            dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
            dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))

        return dec_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None, dataset_name=None):
        """
        Main forward pass.
        
        Args:
            x_enc (Tensor): Input sequence [B, L, N]
            x_mark_enc (Tensor): Time features for input
            x_dec, x_mark_dec: Decoder inputs (not used)
            mask: Optional mask
            dataset_name: Optional dataset identifier
            
        Returns:
            Predictions [B, P, N]
        """
        dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec, dataset_name)
        return dec_out[:, -self.pred_len:, :]  # Return last P timesteps
