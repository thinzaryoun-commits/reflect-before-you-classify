#!/bin/bash
#SBATCH --job-name=reflect-classify-sst5
#SBATCH --partition=gpul40,gpu4090,gpua4000,gpu4070ti,gpu3080,gpu3060
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm_sst5_%j.out
#SBATCH --error=logs/slurm_sst5_%j.err

set -e
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs data results
source reflect-env/bin/activate

echo "=== Step 1: prepare SST-5 data (skips if already done) ==="
if [ ! -f data/val_sst5.csv ]; then
    python src/prepare_data_sst5.py
fi

echo "=== Step 2: traditional ML baseline (SST-5) ==="
python src/run_baseline_ml_sst5.py

echo "=== Step 3: LLM single-pass + reflective pipeline (SST-5) ==="
python src/run_llm_pipeline_sst5.py --n -1 --seed 42 --quantize auto

echo "=== Step 4: McNemar's exact test (unconditional reflection vs. single-pass, SST-5) ==="
python src/analyze_results.py results/llm_raw_outputs_sst5_val.jsonl results/llm_raw_outputs_sst5_test.jsonl

echo "=== Done. Check results/*_sst5*.json for output. ==="
