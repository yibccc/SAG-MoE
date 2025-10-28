# Frequently Asked Questions (FAQ)

## General Questions

### Q1: What is SAG-MoE?

**A**: SAG-MoE (Statistics-Aware Gating Mixture-of-Experts) is a deep learning framework for multivariate time series forecasting that:
- Uses interpretable statistical signals for expert routing
- Achieves linear complexity O(N) with respect to the number of variables
- Adaptively balances temporal and cross-variable modeling

### Q2: How does SAG-MoE differ from Transformers?

**A**: Key differences:
- **Complexity**: SAG-MoE is O(NL) vs. Transformer's O(N²) or O(L²)
- **Interpretability**: Statistical routing vs. learned attention
- **Efficiency**: Up to 4× faster on high-dimensional data
- **Design**: Mixture-of-experts vs. monolithic architecture

### Q3: When should I use SAG-MoE?

**A**: SAG-MoE is particularly effective when:
- You have **high-dimensional** multivariate time series (N > 100)
- You need **interpretable** routing decisions
- **Computational efficiency** is important
- Data exhibits **varying patterns** (some temporal, some cross-variable)

## Installation & Setup

### Q4: What are the system requirements?

**A**: Minimum requirements:
- Python 3.8 or higher
- PyTorch 2.0.0 or higher
- 8GB GPU VRAM (for small datasets)
- 16GB RAM

Recommended:
- Python 3.10
- PyTorch 2.0.0+ with CUDA 11.7+
- NVIDIA RTX 4090 (24GB) or equivalent
- 32GB RAM

### Q5: Can I run SAG-MoE without a GPU?

**A**: Yes, but training will be much slower. For quick experiments:
```bash
python run.py --use_gpu false ...
```

For CPU-only environment, training on small datasets like ETTh1 may take hours instead of minutes.

### Q6: How do I install CUDA/PyTorch?

**A**: Follow PyTorch official installation guide:
```bash
# CUDA 11.7
pip install torch==2.0.0 --index-url https://download.pytorch.org/whl/cu117

# CUDA 11.8
pip install torch==2.0.0 --index-url https://download.pytorch.org/whl/cu118

# CPU only
pip install torch==2.0.0 --index-url https://download.pytorch.org/whl/cpu
```

## Data & Datasets

### Q7: Where can I download the datasets?

**A**: All datasets are available at our [Google Drive](https://drive.google.com/drive/folders/1ZOYpTUa82_jCcxIdTmyr0LXQfvaM9vIy?usp=sharing).

### Q8: What format should my custom dataset be in?

**A**: CSV format with:
- **Columns**: Each column = one variable (time series)
- **Rows**: Each row = one timestamp
- **Optional**: First column can be date/time index

Example:
```csv
date,variable1,variable2,variable3
2020-01-01 00:00:00,10.5,20.3,15.2
2020-01-01 01:00:00,11.2,19.8,16.1
```

### Q9: Do I need to normalize my data?

**A**: Yes, normalization is automatically handled by the data loader using z-score normalization:
```
x_normalized = (x - mean) / std
```

## Training & Evaluation

### Q10: How long does training take?

**A**: Approximate training time per epoch:

| Dataset | Variables | Time/Epoch | GPU |
|---------|-----------|------------|-----|
| ETTh1 | 7 | ~2 min | RTX 4090 |
| Weather | 21 | ~5 min | RTX 4090 |
| Electricity | 321 | ~15 min | RTX 4090 |
| Traffic | 862 | ~30 min | RTX 4090 |

Full training (20 epochs): multiply by 20.

### Q11: What hyperparameters should I use?

**A**: We recommend starting with the defaults in `configs/default.yaml`:
- d_model: 128
- d_ff: 256
- e_layers: 2
- batch_size: 32 (reduce for large datasets)
- learning_rate: 0.0001

### Q12: How do I know if my model is training correctly?

**A**: Check for:
- **Decreasing training loss**: Should go down steadily
- **Stable validation loss**: Should not diverge
- **Reasonable convergence**: Typically within 10-20 epochs
- **No NaN values**: Check console output

Example good training log:
```
Epoch 1: Train Loss: 0.452, Val Loss: 0.398
Epoch 2: Train Loss: 0.401, Val Loss: 0.375
Epoch 3: Train Loss: 0.378, Val Loss: 0.361
...
```

### Q13: My model is overfitting. What should I do?

**A**: Try these approaches:
1. **Increase dropout**: `--dropout 0.2` or `0.3`
2. **Reduce model size**: `--d_model 64 --d_ff 128`
3. **Early stopping**: Already enabled with `--patience 3`
4. **More data augmentation**: (requires code modification)

### Q14: Training is too slow. How can I speed it up?

**A**: Several options:
1. **Enable mixed precision**: `--use_amp`
2. **Use multiple GPUs**: `--use_multi_gpu --devices 0,1,2,3`
3. **Reduce sequence length**: `--seq_len 48`
4. **Reduce batch size** and use gradient accumulation
5. **Use fewer workers**: `--num_workers 0` if I/O is not the bottleneck

## Model Usage

### Q15: How do I run ablation studies?

**A**: Use ablation model variants:
```bash
# Without CFAA
python run.py --model SAG_Moe_wo_CFAA ...

# Without TGU  
python run.py --model SAG_Moe_wo_TSGA ...

# Without SAG (static fusion)
python run.py --model SAG_Moe_wo_SAG ...
```

Or use the provided script:
```bash
bash scripts/run_ablation.sh
```

### Q16: Can I use SAG-MoE for other tasks besides forecasting?

**A**: Currently, SAG-MoE is specifically designed for long-term multivariate time series forecasting. For other tasks (classification, anomaly detection), significant modifications would be needed.

### Q17: How do I interpret the gating weights?

**A**: The gating weights show expert importance:
- **High g_cfaa** (close to 1): Strong cross-variable dependencies detected
- **High g_tgu** (close to 1): Strong temporal patterns detected
- **Balanced** (~0.5 each): Both types of structure present

You can analyze weights using tools in `tools/` directory.

## Errors & Troubleshooting

### Q18: CUDA Out of Memory error

**A**: Solutions in order of preference:
1. **Reduce batch size**: `--batch_size 16` or `8`
2. **Reduce model size**: `--d_model 64 --d_ff 128`
3. **Enable mixed precision**: `--use_amp`
4. **Use gradient checkpointing**: (requires code modification)

### Q19: FileNotFoundError: dataset not found

**A**: Check:
1. Dataset is in correct directory: `./dataset/<dataset_name>/`
2. `--root_path` points to correct location
3. `--data_path` filename is correct
4. File permissions are correct

### Q20: RuntimeError: Invalid device ordinal

**A**: GPU device not available. Check:
```python
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"Number of GPUs: {torch.cuda.device_count()}")
```

Then use correct GPU ID: `--gpu 0` (or 1, 2, 3...)

### Q21: Poor performance / Model not converging

**A**: Checklist:
1. **Check data**: Ensure proper format and no NaN values
2. **Increase epochs**: Try `--train_epochs 50`
3. **Adjust learning rate**: Try `1e-5`, `5e-5`, or `5e-4`
4. **Check normalization**: Should be enabled (`--use_norm true`)
5. **Try different model sizes**: Increase `d_model` to 256 or 512

## Results & Comparison

### Q22: How do I compare with baselines?

**A**: Run iTransformer baseline:
```bash
python run.py --model iTransformer --model_id baseline_iTrans ...
```

Then compare metrics in `./results/` directory.

### Q23: Where are the results saved?

**A**: Results are saved in:
- `./results/<experiment_name>/`: Predictions and metrics
- `./checkpoints/<experiment_name>/`: Model checkpoints

### Q24: How do I load a trained model for inference?

**A**: Checkpoints are automatically loaded during testing:
```bash
python run.py --is_training 0 --model_id <your_experiment_name> ...
```

## Advanced Usage

### Q25: Can I modify the SAG statistical features?

**A**: Yes! Edit `model/SAG_Moe.py::StatisticsAwareGating`:
- `compute_lightweight_correlation_proxy()`: Change correlation measure
- `compute_lightweight_temporal_proxy()`: Change temporal proxy

Consider using:
- Mutual information
- Granger causality
- Different spectral features

### Q26: How do I add a new dataset?

**A**: 
1. Add dataset config to `configs/datasets.yaml`
2. Place CSV in `./dataset/<your_dataset>/`
3. Run with `--data custom --enc_in <num_vars> ...`

### Q27: Can I use SAG-MoE with streaming data?

**A**: Currently designed for batch processing. For streaming:
- Modifications needed in data loader
- Implement sliding window inference
- Handle dynamic statistics computation

## Paper & Citation

### Q28: Where is the paper published?

**A**: The paper is published in Neurocomputing (Elsevier). Preprint available on arXiv.

### Q29: How do I cite SAG-MoE?

**A**: 
```bibtex
@article{xiao2025sagmoe,
  title={SAG-MoE: Statistics-Guided Expert Weighting for Multivariate Time Series Forecasting},
  author={Xiao, Bin and Yang, Zhou and He, Xianjie and Wang, Min and Zhang, Xinyi and Hu, Shengtong and Wu, Yanxue},
  journal={Neurocomputing},
  year={2025},
  publisher={Elsevier}
}
```

### Q30: Are pre-trained models available?

**A**: Pre-trained checkpoints will be released soon. Check the Releases page.

## Contributing

### Q31: How can I contribute?

**A**: See [CONTRIBUTING.md](../CONTRIBUTING.md) for guidelines. Contributions welcome for:
- Bug fixes
- Performance improvements
- Documentation
- New features
- Test coverage

### Q32: I found a bug. What should I do?

**A**: Please open an issue on GitHub with:
- Clear description of the bug
- Steps to reproduce
- Expected vs. actual behavior
- Environment details
- Error messages/logs

---

## Still Have Questions?

If your question isn't answered here:
1. Check the [documentation](README.md)
2. Search [existing issues](https://github.com/yibccc/SAG-MoE/issues)
3. Open a new issue with the "question" label
4. Email: wangmin80616@163.com

