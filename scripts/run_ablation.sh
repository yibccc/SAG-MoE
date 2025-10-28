#!/bin/bash

# Ablation Study: Evaluate contribution of each component
# Dataset: ETTh1 (example)
# Prediction horizon: 96 (example)

data_path=ETTh1.csv
data_name=ETTh1
pred_len=96

echo "Running ablation studies..."

# Full SAG-MoE
echo "1/4: Full SAG-MoE model"
python run.py \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path $data_path \
  --model_id Ablation_Full_${pred_len} \
  --model SAG_Moe \
  --data $data_name \
  --features M \
  --seq_len 96 \
  --pred_len $pred_len \
  --e_layers 2 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --d_model 128 \
  --d_ff 256 \
  --des 'Ablation_Full' \
  --itr 1

# Without CFAA (Cross-Variable Feature Aggregation Attention)
echo "2/4: Without CFAA expert"
python run.py \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path $data_path \
  --model_id Ablation_woCFAA_${pred_len} \
  --model SAG_Moe_wo_CFAA \
  --data $data_name \
  --features M \
  --seq_len 96 \
  --pred_len $pred_len \
  --e_layers 2 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --d_model 128 \
  --d_ff 256 \
  --des 'Ablation_woCFAA' \
  --itr 1

# Without TGU (Temporal Gating Unit)
echo "3/4: Without TGU expert"
python run.py \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path $data_path \
  --model_id Ablation_woTGU_${pred_len} \
  --model SAG_Moe_wo_TSGA \
  --data $data_name \
  --features M \
  --seq_len 96 \
  --pred_len $pred_len \
  --e_layers 2 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --d_model 128 \
  --d_ff 256 \
  --des 'Ablation_woTGU' \
  --itr 1

# Without SAG (Statistics-Aware Gating, static 50/50 fusion)
echo "4/4: Without SAG (static fusion)"
python run.py \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path $data_path \
  --model_id Ablation_woSAG_${pred_len} \
  --model SAG_Moe_wo_SAG \
  --data $data_name \
  --features M \
  --seq_len 96 \
  --pred_len $pred_len \
  --e_layers 2 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --d_model 128 \
  --d_ff 256 \
  --des 'Ablation_woSAG' \
  --itr 1

echo "Ablation study completed!"

