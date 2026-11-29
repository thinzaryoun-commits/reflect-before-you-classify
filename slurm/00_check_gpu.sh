#!/bin/bash
echo "=== Partitions and GPU resources (Gres column) ==="
sinfo -o "%20N %10c %10m %25f %10G %P"

echo ""
echo "=== If the above shows a GPU partition (e.g. 'gpu', 'gpu-a100', 'dgx'), request a quick"
echo "=== interactive 2-minute session on it and check nvidia-smi. Replace PARTITION_NAME below:"
echo ""
echo "srun --partition=PARTITION_NAME --gres=gpu:1 --time=00:02:00 --pty nvidia-smi"
