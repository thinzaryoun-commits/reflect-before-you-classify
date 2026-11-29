#!/bin/bash
#SBATCH --job-name=reflect-classify
#SBATCH --partition=gpul40,gpu4090,gpua4000,gpu4070ti,gpu3080,gpu3060
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm_%j.out
#SBATCH --error=logs/slurm_%j.err

set -e
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs data results
source reflect-env/bin/activate

echo "=== Step 1: prepare data (skips if already done) ==="
if [ ! -f data/val.csv ]; then
    python src/prepare_data.py
fi

echo "=== Step 2: traditional ML baseline ==="
python src/run_baseline_ml.py

echo "=== Step 3: LLM single-pass + reflective pipeline ==="
python src/run_llm_pipeline.py --n -1 --seed 42 --quantize auto

echo "=== Step 4: McNemar's exact test (unconditional reflection vs. single-pass) ==="
python src/analyze_results.py results/llm_raw_outputs_val.jsonl results/llm_raw_outputs_test.jsonl

echo "=== Done. Check results/ for the JSON files (val + test in each). ==="
