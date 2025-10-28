#!/bin/bash

# SAG-MoE on Traffic dataset (862 variables)
# Very high-dimensional multivariate time series
# Demonstrates scalability of SAG-MoE

model_name=SAG_Moe
data_path=traffic.csv
data_name=custom

for pred_len in 96 192 336 720
do
    python run.py \
      --is_training 1 \
      --root_path ./dataset/traffic/ \
      --data_path $data_path \
      --model_id SAGMoE_traffic_${pred_len} \
      --model $model_name \
      --data $data_name \
      --features M \
      --seq_len 96 \
      --pred_len $pred_len \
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
      --des 'Exp' \
      --itr 1 \
      --gpu 0
done

