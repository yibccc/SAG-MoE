# Getting Started with SAG-MoE

This guide will help you get started with training and evaluating SAG-MoE on multivariate time series forecasting tasks.

## Table of Contents

- [Installation](#installation)
- [Data Preparation](#data-preparation)
- [Quick Start](#quick-start)
- [Training](#training)
- [Evaluation](#evaluation)
- [Hyperparameter Tuning](#hyperparameter-tuning)

## Installation

### Step 1: Environment Setup

```bash
# Create conda environment
conda create -n sagmoe python=3.8
conda activate sagmoe

# Install PyTorch (choose appropriate version for your CUDA)
# For CUDA 11.7
pip install torch==2.0.0 torchvision==0.15.0 torchaudio==2.0.0 --index-url https://download.pytorch.org/whl/cu117

# For CUDA 11.8
pip install torch==2.0.0 torchvision==0.15.0 torchaudio==2.0.0 --index-url https://download.pytorch.org/whl/cu118

# For CPU only
pip install torch==2.0.0 torchvision==0.15.0 torchaudio==2.0.0
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Verify Installation

```bash
python -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"
```

## Data Preparation

### Download Datasets

1. Download all datasets from [Google Drive](https://drive.google.com/drive/folders/1ZOYpTUa82_jCcxIdTmyr0LXQfvaM9vIy?usp=sharing)

2. Extract and organize the data:

```
SAG-MoE/
└── dataset/
    ├── ETT-small/
    │   ├── ETTh1.csv
    │   ├── ETTh2.csv
    │   ├── ETTm1.csv
    │   └── ETTm2.csv
    ├── weather/
    │   └── weather.csv
    ├── electricity/
    │   └── electricity.csv
    ├── solar_AL/
    │   └── solar_AL.csv
    └── traffic/
        └── traffic.csv
```

### Dataset Statistics

| Dataset | Variables (N) | Timesteps | Frequency | Domain |
|---------|--------------|-----------|-----------|--------|
| ETTh1 | 7 | 17,420 | 1 hour | Electricity |
| ETTh2 | 7 | 17,420 | 1 hour | Electricity |
| ETTm1 | 7 | 69,680 | 15 min | Electricity |
| ETTm2 | 7 | 69,680 | 15 min | Electricity |
| Weather | 21 | 52,696 | 10 min | Meteorology |
| Solar | 137 | 52,560 | 10 min | Energy |
| Electricity | 321 | 26,304 | 1 hour | Energy |
| Traffic | 862 | 17,544 | 1 hour | Transportation |

## Quick Start

### Example 1: Train on ETTh1 with Horizon 96

```bash
python run.py \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTh1.csv \
  --model_id SAGMoE_ETTh1_96 \
  --model SAG_Moe \
  --data ETTh1 \
  --features M \
  --seq_len 96 \
  --pred_len 96 \
  --e_layers 2 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --d_model 128 \
  --d_ff 256 \
  --batch_size 32 \
  --learning_rate 0.0001 \
  --train_epochs 20 \
  --patience 3 \
  --des 'Exp' \
  --itr 1
```

### Example 2: Evaluate Pre-trained Model

```bash
python run.py \
  --is_training 0 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTh1.csv \
  --model_id SAGMoE_ETTh1_96 \
  --model SAG_Moe \
  --data ETTh1 \
  --features M \
  --seq_len 96 \
  --pred_len 96 \
  --e_layers 2 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --d_model 128 \
  --d_ff 256 \
  --itr 1
```

## Training

### Basic Training Command

The general training command format is:

```bash
python run.py \
  --is_training 1 \
  --root_path <path_to_dataset> \
  --data_path <csv_file> \
  --model_id <experiment_name> \
  --model SAG_Moe \
  --data <dataset_name> \
  --features M \
  --seq_len <lookback_length> \
  --pred_len <forecast_horizon> \
  --enc_in <num_variables> \
  --dec_in <num_variables> \
  --c_out <num_variables> \
  --d_model <hidden_dimension> \
  --e_layers <num_layers> \
  --itr <num_runs>
```

### Important Parameters

#### Model Architecture
- `--d_model`: Hidden feature dimension (D). Recommended: 128, 256, 512
- `--d_ff`: FFN dimension. Recommended: 2× or 4× d_model
- `--e_layers`: Number of SAG-MoE layers. Recommended: 1-6

#### Data Configuration
- `--seq_len`: Lookback window length (L). Default: 96
- `--pred_len`: Prediction horizon (P). Options: 96, 192, 336, 720
- `--enc_in`, `--dec_in`, `--c_out`: Number of variables (N)

#### Training Configuration
- `--batch_size`: Batch size. Adjust based on GPU memory
- `--learning_rate`: Learning rate. Default: 1e-4
- `--train_epochs`: Maximum training epochs
- `--patience`: Early stopping patience

### Training on Multiple GPUs

```bash
python run.py \
  --use_multi_gpu \
  --devices 0,1,2,3 \
  ... # other parameters
```

### Mixed Precision Training

For faster training and reduced memory usage:

```bash
python run.py \
  --use_amp \
  ... # other parameters
```

## Evaluation

### Metrics

SAG-MoE is evaluated using:
- **MSE** (Mean Squared Error)
- **MAE** (Mean Absolute Error)

Lower values indicate better performance.

### Test on Pre-trained Model

```bash
python run.py \
  --is_training 0 \
  --model_id <experiment_name> \
  ... # same parameters as training
```

Results will be displayed in the console and saved to `./results/`.

## Hyperparameter Tuning

### Recommended Hyperparameters by Dataset Size

#### Small Datasets (N < 10: ETT datasets)
```
--d_model 128
--d_ff 256
--e_layers 2
--batch_size 32
--learning_rate 0.0001
```

#### Medium Datasets (10 ≤ N < 100: Weather, Solar)
```
--d_model 128
--d_ff 256
--e_layers 2
--batch_size 32
--learning_rate 0.0001
```

#### Large Datasets (N ≥ 100: Electricity, Traffic)
```
--d_model 128
--d_ff 256
--e_layers 2
--batch_size 16-32
--learning_rate 0.0001
```

### Grid Search Example

```bash
for d_model in 64 128 256
do
  for e_layers in 1 2 3
  do
    python run.py \
      --d_model $d_model \
      --e_layers $e_layers \
      --model_id SAGMoE_grid_${d_model}_${e_layers} \
      ... # other parameters
  done
done
```

## Troubleshooting

### Out of Memory

**Solution 1**: Reduce batch size
```bash
--batch_size 16  # or even smaller
```

**Solution 2**: Reduce model size
```bash
--d_model 64 --d_ff 128 --e_layers 1
```

**Solution 3**: Use gradient accumulation (modify code)

### Slow Training

**Solution 1**: Enable mixed precision
```bash
--use_amp
```

**Solution 2**: Use multiple GPUs
```bash
--use_multi_gpu --devices 0,1,2,3
```

**Solution 3**: Reduce sequence length
```bash
--seq_len 48  # instead of 96
```

### Poor Performance

**Check 1**: Data normalization
- Ensure data is properly normalized (z-score)

**Check 2**: Learning rate
- Try different learning rates: 1e-5, 5e-5, 1e-4, 5e-4

**Check 3**: Model capacity
- Increase `d_model` or `e_layers`

**Check 4**: Training epochs
- Increase `train_epochs` if model hasn't converged

## Next Steps

- See [API Reference](API.md) for detailed parameter descriptions
- See [Examples](EXAMPLES.md) for more use cases
- See [Model Architecture](ARCHITECTURE.md) for technical details

## Support

If you encounter any issues:
1. Check the [Troubleshooting](#troubleshooting) section above
2. Search existing [GitHub Issues](https://github.com/yibccc/SAG-MoE/issues)
3. Open a new issue with:
   - Full command you ran
   - Error message
   - Environment details (Python version, PyTorch version, GPU)

