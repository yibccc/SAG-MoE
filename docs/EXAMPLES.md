# SAG-MoE Usage Examples

This document provides practical examples for using SAG-MoE in various scenarios.

## Table of Contents

- [Basic Usage](#basic-usage)
- [Dataset-Specific Examples](#dataset-specific-examples)
- [Ablation Studies](#ablation-studies)
- [Custom Datasets](#custom-datasets)
- [Batch Processing](#batch-processing)

## Basic Usage

### Example 1: Single Experiment on ETTh1

Train SAG-MoE on ETTh1 with prediction horizon 96:

```bash
python run.py \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTh1.csv \
  --model_id SAGMoE_ETTh1_96_example \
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
  --des 'Example1' \
  --itr 1 \
  --gpu 0
```

**Expected Output:**
```
Epoch: 1/20, Steps: 100 | Train Loss: 0.4523
Validation Loss: 0.3891
...
Best model saved at epoch 15
Test MSE: 0.377, MAE: 0.397
```

### Example 2: Multiple Horizons

Run experiments for all four prediction horizons:

```bash
for pred_len in 96 192 336 720
do
  python run.py \
    --is_training 1 \
    --root_path ./dataset/ETT-small/ \
    --data_path ETTh1.csv \
    --model_id SAGMoE_ETTh1_${pred_len} \
    --model SAG_Moe \
    --data ETTh1 \
    --features M \
    --seq_len 96 \
    --pred_len $pred_len \
    --e_layers 2 \
    --enc_in 7 \
    --dec_in 7 \
    --c_out 7 \
    --d_model 128 \
    --d_ff 256 \
    --itr 1
done
```

## Dataset-Specific Examples

### High-Dimensional Dataset: Electricity (N=321)

```bash
python run.py \
  --is_training 1 \
  --root_path ./dataset/electricity/ \
  --data_path electricity.csv \
  --model_id SAGMoE_electricity_96 \
  --model SAG_Moe \
  --data custom \
  --features M \
  --seq_len 96 \
  --pred_len 96 \
  --e_layers 2 \
  --enc_in 321 \
  --dec_in 321 \
  --c_out 321 \
  --d_model 128 \
  --d_ff 256 \
  --batch_size 32 \
  --learning_rate 0.0001 \
  --train_epochs 20 \
  --patience 3 \
  --des 'HighDim' \
  --itr 1
```

### Very High-Dimensional Dataset: Traffic (N=862)

For very high-dimensional datasets, you may need to:
1. Reduce batch size
2. Use gradient accumulation
3. Enable mixed precision training

```bash
python run.py \
  --is_training 1 \
  --root_path ./dataset/traffic/ \
  --data_path traffic.csv \
  --model_id SAGMoE_traffic_96 \
  --model SAG_Moe \
  --data custom \
  --features M \
  --seq_len 96 \
  --pred_len 96 \
  --e_layers 2 \
  --enc_in 862 \
  --dec_in 862 \
  --c_out 862 \
  --d_model 128 \
  --d_ff 256 \
  --batch_size 16 \
  --learning_rate 0.0001 \
  --train_epochs 20 \
  --patience 3 \
  --use_amp \
  --des 'VeryHighDim' \
  --itr 1
```

## Ablation Studies

### Study 1: Impact of CFAA Expert

Compare full model with model without CFAA:

```bash
# Full model
python run.py --model SAG_Moe --model_id Full_ETTh1 --data_path ETTh1.csv ...

# Without CFAA
python run.py --model SAG_Moe_wo_CFAA --model_id woCFAA_ETTh1 --data_path ETTh1.csv ...
```

### Study 2: Impact of TGU Expert

```bash
# Full model
python run.py --model SAG_Moe --model_id Full_ETTh1 --data_path ETTh1.csv ...

# Without TGU
python run.py --model SAG_Moe_wo_TSGA --model_id woTGU_ETTh1 --data_path ETTh1.csv ...
```

### Study 3: Impact of Statistics-Aware Gating

```bash
# Full model (adaptive gating)
python run.py --model SAG_Moe --model_id Full_ETTh1 --data_path ETTh1.csv ...

# Static 50/50 fusion
python run.py --model SAG_Moe_wo_SAG --model_id Static_ETTh1 --data_path ETTh1.csv ...
```

### Run All Ablations

Use the provided script:

```bash
bash scripts/run_ablation.sh
```

## Custom Datasets

### Step 1: Prepare Your Data

Format your CSV file with:
- **Columns**: Each column represents a variable (time series)
- **Rows**: Each row represents a timestamp
- **Optional**: First column can be the date/time index

Example CSV structure:
```
date,var1,var2,var3,...,varN
2020-01-01 00:00:00,10.5,20.3,15.2,...,8.9
2020-01-01 01:00:00,11.2,19.8,16.1,...,9.1
...
```

### Step 2: Place Data File

```bash
mkdir -p ./dataset/my_dataset/
cp my_data.csv ./dataset/my_dataset/
```

### Step 3: Train on Custom Data

```bash
python run.py \
  --is_training 1 \
  --root_path ./dataset/my_dataset/ \
  --data_path my_data.csv \
  --model_id SAGMoE_custom \
  --model SAG_Moe \
  --data custom \
  --features M \
  --seq_len 96 \
  --pred_len 96 \
  --enc_in <YOUR_NUM_VARIABLES> \
  --dec_in <YOUR_NUM_VARIABLES> \
  --c_out <YOUR_NUM_VARIABLES> \
  --d_model 128 \
  --d_ff 256 \
  --itr 1
```

## Batch Processing

### Run Multiple Experiments

Create a script to run multiple configurations:

```bash
#!/bin/bash

# Try different model sizes
for d_model in 64 128 256
do
  for pred_len in 96 192 336 720
  do
    python run.py \
      --model_id SAGMoE_sweep_d${d_model}_p${pred_len} \
      --d_model $d_model \
      --d_ff $((d_model * 2)) \
      --pred_len $pred_len \
      --data_path ETTh1.csv \
      ... # other fixed parameters
  done
done
```

### Parallel Execution

Run multiple experiments in parallel on different GPUs:

```bash
# Terminal 1 - GPU 0
python run.py --gpu 0 --model_id exp1 ... &

# Terminal 2 - GPU 1
python run.py --gpu 1 --model_id exp2 ... &

# Terminal 3 - GPU 2
python run.py --gpu 2 --model_id exp3 ... &
```

## Advanced Usage

### Reproducibility

Set random seed for reproducible results:

```python
# Already implemented in run.py
fix_seed = 2023
random.seed(fix_seed)
torch.manual_seed(fix_seed)
np.random.seed(fix_seed)
```

### Save Predictions

Predictions are automatically saved in:
```
./results/<model_id>_<data>_<seq_len>_<pred_len>/
├── pred.npy       # Predictions
├── true.npy       # Ground truth
└── metrics.txt    # MSE and MAE
```

### Load and Analyze Results

```python
import numpy as np

# Load predictions
pred = np.load('./results/SAGMoE_ETTh1_96_96/pred.npy')
true = np.load('./results/SAGMoE_ETTh1_96_96/true.npy')

# Calculate metrics
mse = ((pred - true) ** 2).mean()
mae = np.abs(pred - true).mean()

print(f'MSE: {mse:.4f}, MAE: {mae:.4f}')
```

## Performance Optimization Tips

### 1. Data Loading

Use multiple workers for faster data loading:
```bash
--num_workers 8  # Adjust based on your CPU cores
```

### 2. Memory Management

Clear cache between experiments:
```bash
python run.py ... && python -c "import torch; torch.cuda.empty_cache()"
```

### 3. Checkpointing

Save disk space by keeping only the best model:
- Best model is automatically saved
- Intermediate checkpoints are not saved by default

## Comparison with Baselines

### Run iTransformer Baseline

```bash
python run.py \
  --model iTransformer \
  --model_id iTransformer_ETTh1_96 \
  --data_path ETTh1.csv \
  ... # same other parameters
```

### Compare Results

After running both models, compare the results in `./results/`:
```bash
cat ./results/SAGMoE_ETTh1_96_96/metrics.txt
cat ./results/iTransformer_ETTh1_96_96/metrics.txt
```

---

For more examples and advanced usage, see the [API Reference](API.md) and [Model Architecture](ARCHITECTURE.md) documentation.

