#!/bin/bash
# Task 3: Representation Analysis
# Part A: Embedding Visualization (PCA/t-SNE/UMAP)
# Part B: Nearest-Neighbor Case Study

set -e
CONDA_NAME="pj1"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

source /inspire/qb-ilm/project/robotsimulation/public/users/wangyifan/miniconda3/bin/activate ${CONDA_NAME}

echo "=========================================="
echo "Task 3: Representation Analysis"
echo "=========================================="

cd "$PROJECT_ROOT"

# Part A: Visualization
echo ""
echo "[Part A] Running embedding visualization..."
python py/visualization.py

# Part B: Nearest Neighbor Analysis
echo ""
echo "[Part B] Running nearest neighbor analysis..."
python py/nearest_neighbor.py

echo ""
echo "Representation analysis complete!"
echo "Visualization plots: results/*_visualization.png"
echo "NN analysis results: results/nearest_neighbor_results.json"
