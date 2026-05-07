#!/bin/bash
# Task 1: Image-Text Retrieval Evaluation
# Compares CLIP, BLIP, and BLIP-2 on COCO val2017 retrieval

set -e
CONDA_NAME="pj1"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

source /inspire/qb-ilm/project/robotsimulation/public/users/wangyifan/miniconda3/bin/activate ${CONDA_NAME}

echo "=========================================="
echo "Task 1: Image-Text Retrieval Evaluation"
echo "=========================================="

cd "$PROJECT_ROOT"

# Run retrieval evaluation for all models
# python -m scripts.py.retrieval
python py/retrieval.py

echo ""
echo "Retrieval evaluation complete!"
echo "Results saved to: results/retrieval_results.json"
echo ""
echo "Note: Full evaluation on 5000 images may take significant time."
echo "To test with fewer samples, modify CAPTIONING_SAMPLE_SIZE in config.py"
