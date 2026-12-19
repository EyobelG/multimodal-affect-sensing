#!/usr/bin/env bash
#SBATCH --job-name=affect-deberta
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

mkdir -p logs
module purge || true
module load python-gpu/3.12.11-cuda12.8

export PYTHONPATH=src
export TOKENIZERS_PARALLELISM=false

echo "Running on GPU:"
nvidia-smi || true

echo "1) Full 16k TF-IDF group-CV baseline..."
python3 scripts/run_baseline.py --dataset dair-ai/emotion --max-samples 16000

echo "2) Multi-model transformer + TF-IDF ensemble (DeBERTa-v3, RoBERTa, ELECTRA)..."
python3 scripts/run_ensemble.py \
  --dataset dair-ai/emotion \
  --epochs 3 \
  --max-samples 16000

echo "3) Speaker-disjoint wav2vec2 benchmark on CREMA-D (91 speakers)..."
python3 scripts/run_crema_d_benchmark.py \
  --dataset AbstractTTS/CREMA-D \
  --max-samples 7442 \
  --n-splits 5
