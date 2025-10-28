# SAG-MoE Results Documentation

This document provides detailed results and analysis from the SAG-MoE paper.

## Main Results Summary

### Performance Comparison

Average MSE and MAE across all prediction horizons (96, 192, 336, 720):

| Dataset | N | SAG-MoE MSE | SAG-MoE MAE | Best Baseline | Improvement |
|---------|---|-------------|-------------|---------------|-------------|
| **ETTh1** | 7 | **0.438** | **0.436** | FEDformer: 0.440 | **0.5%** |
| **ETTh2** | 7 | **0.375** | **0.403** | iTransformer: 0.383 | **2.1%** |
| **ETTm1** | 7 | **0.394** | **0.403** | PatchTST: 0.396 | **0.5%** |
| **ETTm2** | 7 | *0.283* | *0.328* | PatchTST: **0.287** | -1.4% |
| **Weather** | 21 | **0.254** | **0.275** | PatchTST: 0.256 | **0.8%** |
| **Solar** | 137 | **0.230** | **0.260** | iTransformer: 0.233 | **1.3%** |
| **Electricity** | 321 | **0.172** | **0.263** | iTransformer: 0.178 | **3.4%** |
| **Traffic** | 862 | **0.412** | **0.274** | iTransformer: 0.428 | **3.7%** |

**Key Observations**:
- SAG-MoE achieves best or second-best on 7/8 datasets
- Improvements increase with dataset dimensionality (N)
- Largest gains on Electricity (N=321) and Traffic (N=862)

## Detailed Results by Dataset

### ETTh1 (Electricity Transformer Temperature - Hourly)

| Horizon | MSE | MAE | Best Baseline | Gain |
|---------|-----|-----|---------------|------|
| 96 | 0.377 | 0.397 | FEDformer: 0.376 | -0.3% |
| 192 | 0.428 | **0.427** | TimesNet: 0.436 | **2.1%** |
| 336 | 0.478 | **0.451** | FEDformer: 0.459 | **1.7%** |
| 720 | **0.471** | **0.469** | PatchTST: 0.487 | **3.3%** |
| **Avg** | **0.438** | **0.436** | FEDformer: 0.440 | **0.5%** |

### Electricity (321 variables)

| Horizon | MSE | MAE | Best Baseline | Gain |
|---------|-----|-----|---------------|------|
| 96 | **0.142** | **0.234** | iTransformer: 0.148 | **4.1%** |
| 192 | **0.162** | **0.254** | iTransformer: 0.162 | **0%** |
| 336 | **0.175** | **0.268** | iTransformer: 0.178 | **1.7%** |
| 720 | **0.209** | *0.298* | TimesNet: 0.220 | **5.0%** |
| **Avg** | **0.172** | **0.263** | iTransformer: 0.178 | **3.4%** |

### Traffic (862 variables)

| Horizon | MSE | MAE | Best Baseline | Gain |
|---------|-----|-----|---------------|------|
| 96 | **0.380** | **0.258** | iTransformer: 0.395 | **3.8%** |
| 192 | **0.408** | **0.268** | iTransformer: 0.417 | **2.2%** |
| 336 | **0.416** | **0.276** | iTransformer: 0.433 | **3.9%** |
| 720 | **0.445** | **0.294** | iTransformer: 0.467 | **4.7%** |
| **Avg** | **0.412** | **0.274** | iTransformer: 0.428 | **3.7%** |

## Ablation Study Results

Impact of each component (average across datasets):

| Model Variant | MSE | MAE | Relative Increase |
|---------------|-----|-----|-------------------|
| **Full SAG-MoE** | **0.372** | **0.393** | - |
| w/o CFAA | 0.409 | 0.429 | +10.1% / +9.2% |
| w/o TGU | 0.396 | 0.417 | +6.7% / +6.1% |
| w/o SAG (static) | 0.387 | 0.408 | +4.0% / +3.8% |

**Conclusion**: All three components contribute to performance, with CFAA being the most critical for cross-variable modeling.

## Efficiency Analysis

### Computational Complexity

Theoretical complexity comparison:

| Method | Complexity | Memory | Parameters |
|--------|------------|--------|------------|
| Transformer | O(L²+N) | High | 13.61M |
| iTransformer | O(N²+NL+NP) | Medium | 13.61M |
| PatchTST | O(N²+NL+NP) | Medium | - |
| **SAG-MoE** | **O(NL+NP)** | **Medium** | **8.80M** |

### Actual Runtime (ETTh1, L=96, single GPU)

| Method | Time/Epoch | MACs | Memory |
|--------|------------|------|--------|
| Transformer | ~3.5 min | 4.03G | 6091 MiB |
| iTransformer | ~4.2 min | - | ~5000 MiB |
| **SAG-MoE** | **~2.1 min** | **2.98G** | **4302 MiB** |

### Scalability with Variables (N)

Speed-up ratio over iTransformer:

| Dataset | N | Speed-up |
|---------|---|----------|
| ETTh1 | 7 | 1.0× |
| Weather | 21 | 1.2× |
| Solar | 137 | 2.1× |
| Electricity | 321 | 2.8× |
| **Traffic** | 862 | **4.0×** |

**Conclusion**: SAG-MoE's efficiency advantage grows with dataset dimensionality.

## Interpretability Analysis

### Statistics-Gating Correlation

Relationship between input statistics and gating weights:

| Statistical Proxy | Gate Weight | R² | p-value | Correlation |
|-------------------|-------------|-----|---------|-------------|
| f_corr (correlation) | g_cfaa (CFAA) | 0.508 | 6.48×10⁻¹⁸⁷ | Strong positive |
| f_spec (entropy) | g_tgu (TGU) | 0.351 | 1.18×10⁻¹¹⁴ | Moderate negative |

**Interpretation**:
- Higher cross-variable correlation → CFAA expert favored
- Lower spectral entropy (more structured) → TGU expert favored

### Case Studies

#### Case 1: Stable Period (ETTh1)
- **f_corr**: 0.022 (low cross-variable correlation)
- **f_spec**: 0.350 (low spectral entropy)
- **Gating**: g_tgu=0.544, g_cfaa=0.456
- **Decision**: TGU expert slightly favored (independent temporal patterns)

#### Case 2: Congested Period (Traffic)
- **f_corr**: 0.917 (high cross-variable correlation)
- **f_spec**: 0.188 (low spectral entropy)
- **Gating**: g_tgu=0.470, g_cfaa=0.530
- **Decision**: CFAA expert favored (synchronized sensor behavior)

## Hyperparameter Sensitivity

### Model Dimension (d_model)

| d_model | MSE (ETTh1) | Parameters | Training Time |
|---------|-------------|------------|---------------|
| 64 | 0.445 | 2.2M | Fast |
| **128** | **0.438** | **8.8M** | **Medium** |
| 256 | 0.441 | 35.2M | Slow |
| 512 | 0.443 | 140.8M | Very Slow |

**Recommendation**: d_model=128 provides best trade-off.

### Number of Layers (e_layers)

| e_layers | MSE (ETTh1) | Parameters | Training Time |
|----------|-------------|------------|---------------|
| 1 | 0.452 | 4.4M | Fast |
| **2** | **0.438** | **8.8M** | **Medium** |
| 3 | 0.439 | 13.2M | Slow |
| 6 | 0.441 | 26.4M | Very Slow |

**Recommendation**: e_layers=2 is optimal for most datasets.

### Batch Size

| Batch Size | MSE (ETTh1) | Memory Usage | Training Speed |
|------------|-------------|--------------|----------------|
| 8 | 0.441 | Low | Slow |
| 16 | 0.439 | Medium-Low | Medium |
| **32** | **0.438** | **Medium** | **Fast** |
| 64 | 0.438 | High | Faster |
| 128 | 0.439 | Very High | Fastest |

**Recommendation**: batch_size=32 for most cases. Reduce for large datasets (N>500).

## Statistical Proxy Sensitivity

Impact of different statistical measures:

| Correlation Measure | Aggregation | Avg MSE | Avg MAE | Stability |
|---------------------|-------------|---------|---------|-----------|
| **Group-signal Lagged** | **Median Spectral** | **0.326** | **0.339** | **0.067** |
| Pearson | Mean Spectral | 0.334 | 0.347 | 0.089 |
| Cosine Similarity | Mean Spectral | 0.341 | 0.352 | 0.095 |
| Mutual Information | Median Spectral | 0.329 | 0.342 | 0.078 |

**Conclusion**: Group-signal lagged correlation with median spectral entropy provides best performance and stability.

## Reproducibility

All results in the paper can be reproduced using:

```bash
# Run all experiments
bash scripts/run_all_experiments.sh

# Or individual datasets
bash scripts/run_ETTh1.sh
bash scripts/run_electricity.sh
bash scripts/run_traffic.sh
```

**Expected Runtime**: 10-20 hours on RTX 4090 for all experiments.

**Random Seeds**: Fixed at 2023 for reproducibility.

## Visualization

Results can be visualized using tools in `tools/` directory:
- Prediction plots
- Gating weight analysis
- Ablation study comparisons
- Scalability charts

---

For the complete results and analysis, please refer to our paper in Neurocomputing.

