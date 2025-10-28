# SAG-MoE Architecture Documentation

This document provides detailed technical information about the SAG-MoE model architecture.

## Overview

SAG-MoE (Statistics-Aware Gating Mixture-of-Experts) is a multivariate time series forecasting framework that adaptively balances:
- **Intra-variable temporal modeling** (via TGU)
- **Cross-variable interaction modeling** (via CFAA)

Through statistics-guided expert routing (via SAG).

## Architecture Components

### 1. Variable-Centric Embedding

**Input**: Raw time series \( X_{\text{orig}} \in \mathbb{R}^{B \times L \times N} \)
- B: Batch size
- L: Lookback sequence length
- N: Number of variables

**Process**:
```
X_orig^T → Linear(L, D) → X^(0) ∈ ℝ^(B × N × D)
```

**Implementation**: `layers/Embed.py::DataEmbedding_inverted`

### 2. Statistics-Aware Gating (SAG) Module

**Purpose**: Compute adaptive expert weights based on input statistics

**Statistical Proxies**:

#### 2.1 Cross-Variable Dependency Proxy (f_corr)

Measures average maximal lagged correlation:

```
f_corr = (1/N) Σᵢ max_τ |Corr(Xᵢ[1:L-τ], g[1+τ:L])|
```

Where:
- g: Group signal (mean across variables)
- τ ∈ {0, 1, 2}: Small lag set

**Interpretation**: Higher f_corr → stronger cross-variable dependencies → CFAA expert favored

#### 2.2 Temporal Structure Proxy (f_spec)

Median spectral entropy across variables:

```
f_spec = Median({S₁, S₂, ..., Sₙ})
Sᵢ = -Σ P̃ᵢ(f) log P̃ᵢ(f)
```

Where P̃ᵢ(f) is the normalized power spectral density

**Interpretation**: Lower f_spec → more structured temporal patterns → TGU expert favored

#### 2.3 Gating Network

```
F_stats = LayerNorm([f_corr, f_spec, P/L])
[g_tgu, g_cfaa] = Softmax(MLP(F_stats))
```

**Implementation**: `model/SAG_Moe.py::StatisticsAwareGating`

**Complexity**: O(NL log L) for one-time computation, amortized across layers

### 3. Temporal Gating Unit (TGU) Expert

**Purpose**: Capture intra-variable temporal dynamics with channel independence

**Architecture**:

```
Input X ∈ ℝ^(B×N×D)
├─> Linear(D, 4D) + GELU → X_exp ∈ ℝ^(B×N×4D)
├─> Split → U, V ∈ ℝ^(B×N×2D)
├─> Gate: G = σ(Linear(LayerNorm(V)))
├─> Gated: O = U ⊙ G
└─> Project: Y_TGU = LayerNorm(X + Dropout(Linear(O)))
```

**Key Features**:
- Per-variable processing (channel-independent)
- Lightweight gating mechanism
- Residual connections for stable training

**Implementation**: `model/SAG_Moe.py::TemporalGatingUnit`

**Complexity**: O(ND²)

### 4. Cross-Variable Feature Aggregation Attention (CFAA) Expert

**Purpose**: Model inter-variable dependencies with linear complexity

**Architecture**: Two-stage hierarchical attention

#### Stage 1: Feature Dimension Attention

```
W_ch = σ(MLP(AvgPool(X)) + MLP(MaxPool(X)))
X_enh = X ⊙ W_ch
```

**Purpose**: Identify salient feature channels

#### Stage 2: Variable Position Attention

```
W_var = σ(Conv2d(Concat[Mean_D(X_enh), Max_D(X_enh)]))
Y_CFAA = LayerNorm(X + Dropout(Linear(X_enh ⊙ W_var)))
```

**Purpose**: Identify important variables

**Key Features**:
- Hierarchical attention (channel → spatial)
- Linear complexity O(ND²)
- No quadratic N² interactions

**Implementation**: `model/SAG_Moe.py::CrossVariableFeatureAggregationAttention`

### 5. Adaptive Fusion

Combine expert outputs using SAG weights:

```
Y_mixed = g_tgu ⊙ Y_TGU + g_cfaa ⊙ Y_CFAA
X^(l) = LayerNorm(X^(l-1) + Y_mixed)
```

**Broadcasting**: Scalar weights g ∈ ℝ^B are broadcast to match (B, N, D)

### 6. SAG-MoE Layer Stack

Stack E_layers SAG-MoE layers:

```
for l = 1 to E_layers:
    Y_TGU^(l) = TGU(X^(l-1))
    Y_CFAA^(l) = CFAA(X^(l-1))
    [g_tgu, g_cfaa] = SAG(X_orig)  # Computed once, reused
    X^(l) = Fusion(Y_TGU^(l), Y_CFAA^(l), g_tgu, g_cfaa, X^(l-1))
```

### 7. Prediction Head

**Final Projection**:

```
Y_pred = Linear(X^(E_layers)) ∈ ℝ^(B×N×P)
```

Where P is the prediction horizon

## Complexity Analysis

### Time Complexity

| Component | Complexity | Dominant Term |
|-----------|------------|---------------|
| Embedding | O(NLD) | Linear in N, L |
| SAG (one-time) | O(NL log L) | FFT for spectral entropy |
| TGU (per layer) | O(ND²) | Linear projections |
| CFAA (per layer) | O(ND²) | Hierarchical attention |
| Full model | O(E × ND² + NL log L) | Linear in N |

When D and E are fixed hyperparameters: **O(N(L + P))**

### Space Complexity

- **Model parameters**: O(E × D²)
- **Activations**: O(BND)
- **Total**: **O(E × D² + BND)**

### Comparison with Baselines

| Model | Complexity | Scalability |
|-------|------------|-------------|
| Transformer | O(L² + N) | Poor with long sequences |
| iTransformer | O(N² + NL + NP) | Poor with many variables |
| PatchTST | O(N² + NL + NP) | Poor with many variables |
| **SAG-MoE** | **O(NL + NP)** | **Excellent** |

## Model Variants

### Main Model: SAG_Moe.py

Full model with all three components:
- Statistics-Aware Gating (SAG)
- Temporal Gating Unit (TGU)
- Cross-Variable Feature Aggregation Attention (CFAA)

### Ablation Variants

#### SAG_Moe_wo_CFAA.py

Removes the CFAA expert:
- Only TGU expert is used
- Tests importance of cross-variable modeling

**Expected behavior**: Performance drops on datasets with strong cross-variable dependencies (Electricity, Traffic)

#### SAG_Moe_wo_TSGA.py

Removes the TGU expert:
- Only CFAA expert is used
- Tests importance of temporal modeling

**Expected behavior**: Performance drops on datasets with strong temporal patterns (ETT datasets)

#### SAG_Moe_wo_SAG.py

Removes statistics-aware gating:
- Uses static 50/50 fusion: g_tgu = g_cfaa = 0.5
- Tests importance of adaptive routing

**Expected behavior**: Moderate performance drop, showing value of data-driven routing

## Key Design Principles

### 1. Channel Independence (TGU)

All operations in TGU are applied independently to each variable:
- No cross-variable mixing
- Parallel processing possible
- Scalable to high-dimensional data

### 2. Hierarchical Attention (CFAA)

Avoid quadratic N² complexity through sequential attention:
1. First identify important features (channel attention)
2. Then identify important variables (spatial attention)

### 3. Statistics-Guided Routing (SAG)

Use interpretable data statistics rather than learned routing:
- Transparent decision-making
- Generalizes better to different data regimes
- No additional parameters to learn

### 4. Linear Complexity

Both experts designed for linear scaling:
- TGU: O(ND²) per layer
- CFAA: O(ND²) per layer
- No O(N²) operations

## Implementation Details

### Activation Functions

- **TGU Gating**: Sigmoid (for gate values in [0,1])
- **TGU Expansion**: GELU
- **CFAA**: Sigmoid (for attention weights)

### Normalization

- **LayerNorm** is used throughout for stability
- Applied before and after each module

### Dropout

- Applied in both TGU and CFAA
- Default rate: 0.1
- Helps prevent overfitting

### Residual Connections

All modules use residual connections:
```
Output = LayerNorm(Input + Module(Input))
```

Benefits:
- Stable gradient flow
- Easier optimization
- Better convergence

## Forward Pass Example

For a batch of multivariate time series:

```python
# Input
X_orig = torch.randn(32, 96, 7)  # [B, L, N]

# 1. Embedding
X = embedding(X_orig.transpose(1, 2))  # [B, N, D]

# 2. SAG-MoE Layers
for layer in layers:
    # Compute expert outputs
    Y_tgu = tgu_expert(X)    # [B, N, D]
    Y_cfaa = cfaa_expert(X)  # [B, N, D]
    
    # Compute gating weights (from original input)
    g_tgu, g_cfaa = sag_module(X_orig)  # [B], [B]
    
    # Adaptive fusion
    X = layer_norm(X + g_tgu * Y_tgu + g_cfaa * Y_cfaa)

# 3. Prediction
Y_pred = projection(X)  # [B, N, P]
```

## Model Initialization

Default initialization:
- **Linear layers**: Xavier uniform
- **LayerNorm**: weights=1, bias=0
- **Bias terms**: zeros

## Training Details

### Loss Function

Mean Squared Error (MSE):
```
L = (1/BNP) Σ (Y_pred - Y_true)²
```

### Optimizer

Adam optimizer with:
- Learning rate: 1e-4
- β₁ = 0.9, β₂ = 0.999
- Weight decay: 0 (no L2 regularization)

### Learning Rate Schedule

ReduceLROnPlateau:
- Factor: 0.5
- Patience: 10 epochs
- Monitor: Validation loss

### Early Stopping

- Patience: 3 epochs (default)
- Monitor: Validation loss
- Restore best weights

## Memory Footprint

Approximate GPU memory usage:

| Dataset | N | D | Batch Size | Memory |
|---------|---|---|------------|--------|
| ETTh1 | 7 | 128 | 32 | ~2 GB |
| Weather | 21 | 128 | 32 | ~3 GB |
| Electricity | 321 | 128 | 32 | ~8 GB |
| Traffic | 862 | 128 | 16 | ~12 GB |

For large datasets, reduce:
- `batch_size`
- `d_model`
- `d_ff`

---

For implementation details, see the source code in `model/SAG_Moe.py`.

