#!/bin/bash
#SBATCH --job-name=reflect-classify-gated
#SBATCH --partition=gpul40,gpu4090,gpua4000,gpu4070ti,gpu3080,gpu3060
#SBATCH --exclude=gpu06
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm_gated_%j.out
#SBATCH --error=logs/slurm_gated_%j.err

set -e
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs data results
source reflect-env/bin/activate

if [ ! -f data/val.csv ]; then
    echo "=== data/val.csv not found -- run submit_job.sbatch first (or src/prepare_data.py) ==="
    exit 1
fi

echo "=== Confidence-gated reflective pipeline (binary SST-2, val + test) ==="
python src/run_llm_pipeline_gated.py --n -1 --seed 42 --quantize auto

echo "=== McNemar's exact test (confidence-gated reflection vs. single-pass) ==="
python src/analyze_results.py results/llm_raw_outputs_gated_val.jsonl results/llm_raw_outputs_gated_test.jsonl

echo "=== Done. Check results/llm_metrics_gated.json ==="
