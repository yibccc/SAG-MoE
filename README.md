# SAG-MoE: Statistics-Guided Expert Weighting for Multivariate Time Series Forecasting

[![Paper](https://img.shields.io/badge/Paper-Preprint-blue)](https://arxiv.org/abs/placeholder)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0.0-orange.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official PyTorch implementation of **"SAG-MoE: Statistics-Guided Expert Weighting for Multivariate Time Series Forecasting"** (preprint; under review).

> **Authors**: Bin Xiao*, Zhou Yang*, Xianjie He, Min Wang†, Xinyi Zhang, Shengtong Hu, Yanxue Wu  
> (*Equal contribution, †Corresponding author)

---

## 📖 Abstract

Time series forecasting (TSF) models future trajectories by exploiting historical patterns and cross-variable dependencies in sequential data. Popular Transformer-based TSF methods deliver strong accuracy but incur **quadratic complexity**, whereas efficient MLP-based models often overlook **inter-variable interactions**. 

We propose **SAG-MoE**, a statistics-guided mixture-of-experts framework that addresses this fundamental trade-off through:

1. **Statistics-Aware Gating (SAG)**: Computes robust statistical proxies—**group-signal lagged correlation** and **median spectral entropy**—to produce interpretable expert weights
2. **Temporal Gating Unit (TGU)**: Captures per-variable temporal dynamics via lightweight gating with **channel independence**
3. **Cross-Variable Feature Aggregation Attention (CFAA)**: Models inter-variable interactions through **hierarchical attention**

**Key Achievement**: Interpretable architecture with **linear complexity O(N(L+P))** that consistently outperforms 7 state-of-the-art baselines on 8 benchmarks.

---

## 🏗️ Framework Architecture

<p align="center">
  <img src="images/f1-SAG-MoE.png" width="90%">
</p>

**Figure 1**: SAG-MoE framework overview. The model processes input time series through Variable-Centric Embedding, then applies a stack of SAG-MoE layers where TGU and CFAA experts operate in parallel. The Statistics-Aware Gating (SAG) module computes adaptive weights from input statistics to dynamically combine expert outputs.

### Core Components

#### 1. Statistics-Aware Gating (SAG) Module

<p align="center">
  <img src="images/f2-SAG.png" width="75%">
</p>

**Purpose**: Intelligently routes between experts based on interpretable statistical signals.

**Computed Features**:
- **f_corr**: Cross-variable dependency proxy via group-signal lagged correlation
- **f_spec**: Temporal structure proxy via median spectral entropy  
- **P/L**: Prediction ratio (task difficulty indicator)

**Output**: Normalized expert weights `[g_tgu, g_cfaa]` that adaptively balance intra-series and cross-series modeling.

---

#### 2. Temporal Gating Unit (TGU) Expert

<p align="center">
  <img src="images/f3-TGU.png" width="75%">
</p>

**Purpose**: Captures per-variable temporal dynamics with channel independence.

**Key Operations**:
- **Feature Expansion**: Linear projection with GELU activation to expand dimensions
- **Data-Dependent Gating**: Spatial gating unit modulates features per-variable
- **Channel Independence**: No cross-variable mixing (linear complexity in N)

**Complexity**: O(ND²) per layer

---

#### 3. Cross-Variable Feature Aggregation Attention (CFAA) Expert

<p align="center">
  <img src="images/f4-CFAA.png" width="75%">
</p>

**Purpose**: Models inter-variable interactions through hierarchical attention.

**Two-Stage Design**:
- **Stage 1 - Feature Dimension Attention**: Identifies salient feature channels via global pooling + MLP
- **Stage 2 - Variable Position Attention**: Identifies important variables via lightweight convolution

**Complexity**: O(ND²) per layer (avoids quadratic N² interactions)

---

## 🚀 Main Results

### State-of-the-Art Performance

SAG-MoE achieves **best or second-best** performance on **7 out of 8** benchmark datasets:

| Dataset | Variables (N) | SAG-MoE | Best Baseline | Improvement |
|:--------|:--------------|:--------|:--------------|:------------|
| **ETTh1** | 7 | **0.438** / **0.436** | FEDformer: 0.440 | **0.5%** ↓ |
| **ETTh2** | 7 | **0.375** / **0.403** | iTransformer: 0.383 | **2.1%** ↓ |
| **ETTm1** | 7 | **0.394** / **0.403** | PatchTST: 0.396 | **0.5%** ↓ |
| **ETTm2** | 7 | *0.283* / *0.328* | PatchTST: **0.287** | 1.4% ↑ |
| **Weather** | 21 | *0.254* / **0.275** | PatchTST: **0.256** | **0.8%** ↓ |
| **Solar** | 137 | **0.230** / **0.260** | iTransformer: 0.233 | **1.3%** ↓ |
| **Electricity** | 321 | **0.172** / **0.263** | iTransformer: 0.178 | **3.4%** ↓ |
| **Traffic** | 862 | **0.412** / **0.274** | iTransformer: 0.428 | **3.7%** ↓ |

*Values shown as MSE / MAE. **Bold** = best result, *Italic* = second-best.*

**Key Observation**: Performance gains **increase with dataset dimensionality**, with largest improvements on Electricity (N=321: **3.4%**) and Traffic (N=862: **3.7%**).

---

## 📊 Interpretability: Statistics-Driven Expert Routing

### How SAG Routes Experts

The SAG module makes **transparent routing decisions** based on interpretable data statistics:

<p align="center">
  <img src="images/f6a-correlation_scatter.png" width="45%">
  <img src="images/f6b-entropy_scatter.png" width="45%">
</p>

**Left**: Cross-variable correlation proxy (f_corr) **strongly predicts** CFAA expert weight (R² = 0.508, p < 10⁻¹⁸⁰)  
**Right**: Spectral entropy (f_spec) **negatively correlates** with TGU expert weight (R² = 0.351, p < 10⁻¹¹⁰)

### Real-World Case Studies

<p align="center">
  <img src="images/f7a-case_study_stable.png" width="70%">
</p>

**Case 1 (Stable Period - ETTh1)**: Low cross-correlation (0.022) → SAG favors **TGU expert** (0.544) for independent temporal modeling

<p align="center">
  <img src="images/f7b-case_study_congested.png" width="70%">
</p>

**Case 2 (Congested Traffic)**: High cross-correlation (0.917) → SAG favors **CFAA expert** (0.530) for synchronized sensor modeling

---

## ⚡ Computational Efficiency

### Linear Complexity Advantage

| Method | Complexity | Scalability |
|:-------|:-----------|:------------|
| Transformer | O(L² + N) | ❌ Poor with long sequences |
| iTransformer | O(N² + NL + NP) | ❌ Poor with many variables |
| PatchTST | O(N² + NL + NP) | ❌ Poor with many variables |
| **SAG-MoE (Ours)** | **O(NL + NP)** | ✅ **Excellent** |

### Practical Speed-Up

<p align="center">
  <img src="images/f11-scalability.png" width="65%">
</p>

SAG-MoE achieves up to **4× speed-up** over iTransformer on Traffic dataset (N=862), with efficiency gains **increasing with dimensionality**.

### Resource Footprint (ETT-like setting, L=96)

| Metric | SAG-MoE | Transformer | Informer | FEDformer | DLinear |
|:-------|:--------|:------------|:---------|:----------|:--------|
| **Parameters** | **8.80M** | 13.61M | 14.39M | 20.68M | 0.14M |
| **MACs** | **2.98G** | 4.03G | 3.93G | 4.41G | 0.04G |
| **GPU Memory** | **4302 MiB** | 6091 MiB | 3869 MiB | 4143 MiB | 686 MiB |

**SAG-MoE strikes an optimal balance**: competitive accuracy with moderate computational cost.

---

## 🔬 Ablation Studies

### Component Contribution

Each component of SAG-MoE contributes to overall performance:

| Model Variant | Avg MSE | Avg MAE | Performance Drop |
|:-------------|:--------|:--------|:-----------------|
| **SAG-MoE (Full)** | **0.372** | **0.393** | - |
| w/o CFAA Expert | 0.409 | 0.429 | +10.1% / +9.2% |
| w/o TGU Expert | 0.396 | 0.417 | +6.7% / +6.1% |
| w/o SAG (static α=0.5) | 0.387 | 0.408 | +4.0% / +3.8% |

<p align="center">
  <img src="images/f5a-ablation_electricity.png" width="45%">
  <img src="images/f5b-ablation_traffic.png" width="45%">
</p>

**Findings**:
- **CFAA removal** causes largest degradation → cross-variable modeling is critical
- **TGU removal** shows moderate impact → temporal modeling is complementary
- **SAG removal** (static fusion) reduces performance → adaptive routing adds value beyond simple ensembling

### Design Choice Validation

<p align="center">
  <img src="images/f8a-activation_mae_electricity.png" width="45%">
  <img src="images/f8b-activation_mae_traffic.png" width="45%">
</p>

**Activation function study**: GELU provides robust performance across datasets for TGU expert.

<p align="center">
  <img src="images/f10a-attention_electricity.png" width="45%">
  <img src="images/f10b-attention_traffic.png" width="45%">
</p>

**Attention mechanism study**: Hierarchical attention (ours) achieves competitive performance with linear complexity.

### Statistical Proxy Sensitivity

<p align="center">
  <img src="images/f12a-sensitivity_error.png" width="45%">
  <img src="images/f12b-sensitivity_stability.png" width="45%">
</p>

**Group-signal lagged correlation + median spectral entropy** achieves:
- ✅ Lowest error (MSE: 0.326, MAE: 0.339)
- ✅ Highest stability (σ = 0.067)

Alternative measures (Pearson correlation, cosine similarity) degrade performance by 2.5-4.6%.
---

<p align="center">
  <i>SAG-MoE provides a transparent and efficient paradigm for adaptive forecasting in complex multivariate time series.</i>
</p>
