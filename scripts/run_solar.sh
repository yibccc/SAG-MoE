#!/bin/bash

model_name=SAG_Moe
data_path=solar_AL.csv
data_name=custom

for pred_len in 96 192 336 720
do
    python run.py \
      --is_training 1 \
      --root_path ./dataset/solar_AL/ \
      --data_path $data_path \
      --model_id SAGMoE_solar_${pred_len} \
      --model $model_name \
      --data $data_name \
      --features M \
      --seq_len 96 \
      --pred_len $pred_len \
      --e_layers 2 \
      --enc_in 137 \
      --dec_in 137 \
      --c_out 137 \
      --d_model 128 \
      --d_ff 256 \
      --batch_size 32 \
      --learning_rate 0.0001 \
      --train_epochs 20 \
      --patience 3 \
      --des 'Exp' \
      --itr 1 \
      --gpu 0
done

