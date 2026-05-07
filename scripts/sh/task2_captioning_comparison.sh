#!/bin/bash
# Task 2 Extension: BLIP vs BLIP-2 Captioning Case Comparison
# 展示BLIP和BLIP-2在同一批图片上的caption生成对比案例

set -e
CONDA_NAME="pj1"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

source /inspire/qb-ilm/project/robotsimulation/public/users/wangyifan/miniconda3/bin/activate ${CONDA_NAME}

echo "=========================================="
echo "Task 2 Extension: Captioning Case Comparison"
echo "=========================================="

cd "$PROJECT_ROOT"

# 运行captioning案例对比脚本
# 可通过 --num-samples 参数指定样本数量（默认8）
NUM_SAMPLES=${1:-8}

python py/captioning_comparison.py --num-samples ${NUM_SAMPLES}

echo ""
echo "Comparison complete!"
echo "Results saved to: results/blip_vs_blip2_captioning_comparison.png"
echo "JSON data saved to: results/blip_vs_blip2_captioning_comparison.json"
