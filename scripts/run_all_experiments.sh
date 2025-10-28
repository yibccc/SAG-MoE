#!/bin/bash

# Run all experiments to reproduce paper results
# 8 datasets × 4 prediction horizons = 32 experiments
# WARNING: This will take significant time!

echo "======================================"
echo "SAG-MoE: Full Experiment Suite"
echo "======================================"
echo "This script will run 32 experiments"
echo "Estimated total time: 10-20 hours (GPU-dependent)"
echo "======================================"

# Run all datasets
bash scripts/run_ETTh1.sh
bash scripts/run_ETTh2.sh
bash scripts/run_ETTm1.sh
bash scripts/run_ETTm2.sh
bash scripts/run_weather.sh
bash scripts/run_solar.sh
bash scripts/run_electricity.sh
bash scripts/run_traffic.sh

echo "All experiments completed!"
echo "Results saved in ./results/"
echo "Checkpoints saved in ./checkpoints/"

