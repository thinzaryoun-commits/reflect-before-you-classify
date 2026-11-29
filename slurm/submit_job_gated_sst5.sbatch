#!/bin/bash
#SBATCH --job-name=reflect-classify-gated-sst5
#SBATCH --partition=gpul40,gpu4090,gpua4000,gpu4070ti,gpu3080,gpu3060
#SBATCH --exclude=gpu06
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm_gated_sst5_%j.out
#SBATCH --error=logs/slurm_gated_sst5_%j.err

set -e
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs data results
source reflect-env/bin/activate

if [ ! -f data/val_sst5.csv ]; then
    echo "=== data/val_sst5.csv not found -- run submit_job_sst5.sbatch first (or src/prepare_data_sst5.py) ==="
    exit 1
fi

echo "=== Confidence-gated reflective pipeline (SST-5, val + test) ==="
python src/run_llm_pipeline_gated_sst5.py --n -1 --seed 42 --quantize auto

echo "=== McNemar's exact test (confidence-gated reflection vs. single-pass, SST-5) ==="
python src/analyze_results.py results/llm_raw_outputs_gated_sst5_val.jsonl results/llm_raw_outputs_gated_sst5_test.jsonl

echo "=== Done. Check results/llm_metrics_gated_sst5.json ==="
