# SAG-MoE: Statistics-Guided Expert Weighting for Multivariate Time Series Forecasting

[![Paper](https://img.shields.io/badge/Paper-Neurocomputing-blue)](https://arxiv.org/abs/placeholder)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0.0-orange.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official PyTorch implementation of **"SAG-MoE: Statistics-Guided Expert Weighting for Multivariate Time Series Forecasting"** published in *Neurocomputing*.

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

## 📦 Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/yibccc/SAG-MoE.git
cd SAG-MoE

# Create environment
conda create -n sagmoe python=3.8
conda activate sagmoe

# Install dependencies
pip install -r requirements.txt
```

### Download Datasets

All 8 benchmark datasets available at: [Google Drive](https://drive.google.com/drive/folders/1ZOYpTUa82_jCcxIdTmyr0LXQfvaM9vIy?usp=sharing)

Organize as:
```
SAG-MoE/dataset/
├── ETT-small/      # ETTh1, ETTh2, ETTm1, ETTm2
├── weather/        # Weather (21 variables)
├── solar_AL/       # Solar (137 stations)
├── electricity/    # Electricity (321 customers)
└── traffic/        # Traffic (862 sensors)
```

### Train on ETTh1

```bash
python run.py \
  --is_training 1 \
  --model SAG_Moe \
  --data ETTh1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTh1.csv \
  --model_id SAGMoE_ETTh1_96 \
  --features M \
  --seq_len 96 \
  --pred_len 96 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --d_model 128 \
  --d_ff 256 \
  --e_layers 2
```

### Reproduce All Paper Results

```bash
# Run all 8 datasets × 4 horizons = 32 experiments
bash scripts/run_all_experiments.sh
```

For detailed usage, see [Getting Started Guide](docs/GETTING_STARTED.md) and [Examples](docs/EXAMPLES.md).

---

## 🎯 Key Contributions

### 1. Statistics-Guided Expert Routing

Unlike learned routing in traditional MoE, SAG uses **interpretable statistical signals**:

**Cross-Variable Dependency Proxy** (f_corr):
```
f_corr = (1/N) Σᵢ max_τ∈{0,1,2} |Corr(Xᵢ, group_signal)|
```

**Temporal Structure Proxy** (f_spec):
```
f_spec = Median({S₁, S₂, ..., Sₙ})
where Sᵢ = spectral entropy of variable i
```

These statistics drive **transparent routing decisions**:
- High f_corr → CFAA expert (cross-variable modeling)
- Low f_spec → TGU expert (temporal modeling)

### 2. Linear-Complexity Experts

Both experts designed for **O(ND²)** complexity per layer:

**TGU (Temporal Gating Unit)**:
- Channel-independent processing (no cross-variable mixing)
- Data-dependent per-variable gating
- Residual connections for stability

**CFAA (Cross-Variable Feature Aggregation Attention)**:
- Hierarchical attention (channel → spatial)
- Avoids quadratic O(N²) interactions
- Lightweight convolution for local relationships

**Combined**: O(E_layers × ND² + NL log L) ≈ **O(N(L+P))** when D, E_layers fixed

### 3. Adaptive Fusion

Expert outputs combined via learned gates:
```
Y_mixed = g_tgu ⊙ Y_TGU + g_cfaa ⊙ Y_CFAA
X_out = LayerNorm(X_in + Y_mixed)
```

Broadcasting enables **per-sample adaptive routing** while maintaining efficiency.

---

## 📈 Comprehensive Experimental Results

### Detailed Performance (All Horizons)

Average across prediction horizons {96, 192, 336, 720}:

<details>
<summary><b>Click to expand full results table</b></summary>

| Dataset | iTransformer | PatchTST | TSMixer | Crossformer | TimesNet | DLinear | FEDformer | **SAG-MoE** |
|:--------|:-------------|:---------|:--------|:------------|:---------|:--------|:----------|:------------|
| **ETTh1** (MSE/MAE) | 0.454/0.447 | 0.453/0.446 | 0.463/0.452 | 0.529/0.522 | 0.458/0.450 | 0.456/0.452 | *0.440*/0.460 | **0.438**/**0.436** |
| **ETTh2** (MSE/MAE) | 0.383/0.407 | *0.385*/0.410 | 0.401/0.417 | 0.942/0.684 | 0.414/0.427 | 0.559/0.515 | 0.437/0.449 | **0.375**/**0.403** |
| **ETTm1** (MSE/MAE) | 0.407/0.410 | *0.396*/*0.406* | 0.398/0.407 | 0.513/0.496 | 0.400/*0.406* | 0.403/0.407 | 0.448/0.452 | **0.394**/**0.403** |
| **ETTm2** (MSE/MAE) | 0.288/0.332 | **0.287**/**0.330** | 0.289/0.333 | 0.757/0.610 | 0.291/0.333 | 0.350/0.401 | 0.305/0.349 | *0.283*/*0.328* |
| **Weather** (MSE/MAE) | 0.258/0.278 | **0.256**/*0.279* | **0.256**/*0.279* | 0.259/0.315 | 0.259/0.287 | 0.265/0.317 | 0.309/0.360 | *0.254*/**0.275** |
| **Solar** (MSE/MAE) | *0.233*/*0.262* | 0.236/0.266 | 0.260/0.297 | 0.641/0.639 | 0.301/0.319 | 0.330/0.401 | 0.291/0.381 | **0.230**/**0.260** |
| **Electricity** (MSE/MAE) | *0.178*/*0.270* | 0.189/0.276 | 0.186/0.287 | 0.244/0.334 | 0.192/0.295 | 0.212/0.300 | 0.214/0.327 | **0.172**/**0.263** |
| **Traffic** (MSE/MAE) | *0.428*/*0.282* | 0.454/0.286 | 0.522/0.357 | 0.550/0.304 | 0.620/0.336 | 0.625/0.383 | 0.610/0.376 | **0.412**/**0.274** |

</details>

### Scalability Analysis

<p align="center">
  <img src="images/f11-scalability.png" width="70%">
</p>

**Speed-up over iTransformer increases with dimensionality**:
- ETTh1 (N=7): 1.0× baseline
- Solar (N=137): 2.1× faster
- Electricity (N=321): 2.8× faster  
- **Traffic (N=862): 4.0× faster**

---

## 🔍 Understanding SAG-MoE

### Why It Works: The Accuracy-Efficiency Trade-off

**Problem**: Existing methods face a dilemma:
- 🔴 **Transformers**: High accuracy but O(N²) complexity → slow on high-dimensional data
- 🔵 **MLPs**: Fast but channel-independent → miss cross-variable patterns

**SAG-MoE Solution**: **Adaptive allocation** of computation
- When data shows **cross-variable coupling** → use CFAA (cross-variable expert)
- When data shows **temporal structure** → use TGU (temporal expert)
- Route based on **interpretable statistics** → transparent decisions

### Interpretable Routing in Action

**Scenario 1**: Stable ETT data (weak cross-correlation)
```
f_corr = 0.022 (low) + f_spec = 0.350 (moderate)
→ g_tgu = 0.544, g_cfaa = 0.456
→ SAG: "Use TGU for independent temporal patterns"
```

**Scenario 2**: Traffic congestion (strong sensor synchronization)
```
f_corr = 0.917 (high) + f_spec = 0.188 (low)  
→ g_tgu = 0.470, g_cfaa = 0.530
→ SAG: "Use CFAA for synchronized behavior"
```

---

## 🧪 Ablation Insights

<p align="center">
  <img src="images/f5a-ablation_electricity.png" width="45%">
  <img src="images/f5b-ablation_traffic.png" width="45%">
</p>

**Removing CFAA**: +10.1% MSE increase → cross-variable modeling **essential**  
**Removing TGU**: +6.7% MSE increase → temporal modeling **complementary**  
**Removing SAG**: +4.0% MSE increase → adaptive routing **valuable**

All components contribute, with CFAA being most critical for high-dimensional datasets.

---

## 🛠️ Getting Started

### Minimal Example

Train on your dataset:
```bash
python run.py \
  --is_training 1 \
  --model SAG_Moe \
  --data <your_dataset> \
  --root_path <path_to_data> \
  --data_path <file.csv> \
  --model_id <experiment_name> \
  --enc_in <num_variables> \
  --dec_in <num_variables> \
  --c_out <num_variables> \
  --pred_len 96
```

### Batch Experiments

Run all benchmarks:
```bash
bash scripts/run_all_experiments.sh  # 8 datasets × 4 horizons
```

Single dataset:
```bash
bash scripts/run_ETTh1.sh           # ETTh1 all horizons
bash scripts/run_electricity.sh     # Electricity all horizons
bash scripts/run_traffic.sh         # Traffic all horizons
```

Ablation studies:
```bash
bash scripts/run_ablation.sh        # Compare all variants
```

---

## 📚 Documentation

For detailed information:

- 📘 [Getting Started Guide](docs/GETTING_STARTED.md) - Installation, data prep, first steps
- 📗 [Usage Examples](docs/EXAMPLES.md) - Practical examples for common tasks
- 📕 [Architecture Details](docs/ARCHITECTURE.md) - Technical deep-dive
- 📙 [FAQ](docs/FAQ.md) - Common questions and troubleshooting
- 📔 [Results Documentation](docs/RESULTS.md) - Detailed experimental analysis

---

## 🎓 Citation

If you find SAG-MoE useful for your research, please cite:

```bibtex
@article{xiao2025sagmoe,
  title={SAG-MoE: Statistics-Guided Expert Weighting for Multivariate Time Series Forecasting},
  author={Xiao, Bin and Yang, Zhou and He, Xianjie and Wang, Min and Zhang, Xinyi and Hu, Shengtong and Wu, Yanxue},
  journal={Neurocomputing},
  year={2025},
  publisher={Elsevier}
}
```

---

## 📧 Contact & Support

- **Corresponding Author**: Min Wang ([wangmin80616@163.com](mailto:wangmin80616@163.com))
- **Issues**: [GitHub Issues](https://github.com/yibccc/SAG-MoE/issues)
- **Pull Requests**: Contributions welcome! See [CONTRIBUTING.md](CONTRIBUTING.md)

---

## 📜 License

This project is licensed under the MIT License - see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgments

We thank the authors of baseline methods and benchmark datasets for making their work publicly available, enabling fair comparison and advancing the field of time series forecasting.

**Funding**: [Please add funding information]

---

## 🔗 Resources

- 📄 **Paper**: [Neurocomputing (coming soon)](https://arxiv.org/abs/placeholder)
- 💾 **Datasets**: [Google Drive Link](https://drive.google.com/drive/folders/1ZOYpTUa82_jCcxIdTmyr0LXQfvaM9vIy?usp=sharing)
- 💻 **Code**: [GitHub Repository](https://github.com/yibccc/SAG-MoE)

---

<p align="center">
  <i>SAG-MoE provides a transparent and efficient paradigm for adaptive forecasting in complex multivariate time series.</i>
</p>
