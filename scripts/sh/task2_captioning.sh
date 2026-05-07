#!/bin/bash
# Task 2: Image Captioning Comparison
# Compares BLIP and BLIP-2 captioning on COCO val2017

set -e
CONDA_NAME="pj1"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

source /inspire/qb-ilm/project/robotsimulation/public/users/wangyifan/miniconda3/bin/activate ${CONDA_NAME}

echo "=========================================="
echo "Task 2: Image Captioning Comparison"
echo "=========================================="

cd "$PROJECT_ROOT"

# Run captioning evaluation
python py/captioning.py

echo ""
echo "Captioning evaluation complete!"
echo "Results saved to: results/captioning_results.json"
echo ""
echo "Metrics computed: BLEU-4, CIDEr (and METEOR, ROUGE-L, SPICE if pycocoevalcap installed)"
