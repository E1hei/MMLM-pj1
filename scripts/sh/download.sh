#!/bin/bash
# Download COCO val2017 dataset and pretrained models

set -e
CONDA_NAME="pj1"
# Get the script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

conda activate ${CONDA_NAME}
echo "=========================================="
echo "PJ1 Data and Model Download Script"
echo "=========================================="

# Create directories
mkdir -p "$PROJECT_ROOT/datasets/val2017"
mkdir -p "$PROJECT_ROOT/datasets/annotations"
mkdir -p "$PROJECT_ROOT/models"

# Download COCO val2017 images
echo ""
echo "[1/4] Downloading COCO val2017 images..."
if [ -d "$PROJECT_ROOT/datasets/val2017" ] && [ "$(ls -A $PROJECT_ROOT/datasets/val2017 2>/dev/null)" ]; then
    echo "COCO val2017 images already exist, skipping download."
else
    wget -c http://images.cocodataset.org/zips/val2017.zip \
        -O "$PROJECT_ROOT/datasets/val2017.zip"
    unzip -q "$PROJECT_ROOT/datasets/val2017.zip" -d "$PROJECT_ROOT/datasets/"
    rm "$PROJECT_ROOT/datasets/val2017.zip"
    echo "COCO val2017 images downloaded successfully."
fi

# Download COCO annotations
echo ""
echo "[2/4] Downloading COCO annotations..."
if [ -f "$PROJECT_ROOT/datasets/annotations/captions_val2017.json" ]; then
    echo "COCO annotations already exist, skipping download."
else
    wget -c http://images.cocodataset.org/annotations/annotations_trainval2017.zip \
        -O "$PROJECT_ROOT/datasets/annotations_trainval2017.zip"
    unzip -q "$PROJECT_ROOT/datasets/annotations_trainval2017.zip" -d "$PROJECT_ROOT/datasets/"
    rm "$PROJECT_ROOT/datasets/annotations_trainval2017.zip"
    echo "COCO annotations downloaded successfully."
fi

# Install required packages
echo ""
echo "[3/4] Installing Python packages..."
pip install -q torch torchvision transformers salesforce-lavis
pip install -q pillow numpy pandas scipy scikit-learn matplotlib tqdm
pip install -q pycocoevalcap umap-learn

# Download pretrained models via modelscope (as specified in PJ1.md)
echo ""
echo "[4/5] Installing modelscope..."
pip install -q modelscope

# Download models using modelscope
echo ""
echo "[5/5] Downloading pretrained models from modelscope..."

echo "Downloading CLIP (openai-mirror/clip-vit-base-patch32)..."
modelscope download --model openai-mirror/clip-vit-base-patch32 \
    --local_dir "$PROJECT_ROOT/models/clip-vit-base-patch32" || true

echo "Downloading BLIP ITM (thomas/blip-itm-base-coco)..."
modelscope download --model thomas/blip-itm-base-coco \
    --local_dir "$PROJECT_ROOT/models/blip-itm-base-coco" || true

echo "Downloading BLIP-2 ITM (Salesforce/blip2-itm-vit-g-coco)..."
modelscope download --model Salesforce/blip2-itm-vit-g-coco \
    --local_dir "$PROJECT_ROOT/models/blip2-itm-vit-g-coco" || true

echo "Downloading BLIP Captioning (Salesforce/blip-image-captioning-base)..."
modelscope download --model Salesforce/blip-image-captioning-base \
    --local_dir "$PROJECT_ROOT/models/blip-image-captioning-base" || true

echo "Downloading BLIP-2 Captioning (Salesforce/blip2-opt-2.7b-coco)..."
modelscope download --model Salesforce/blip2-opt-2.7b-coco \
    --local_dir "$PROJECT_ROOT/models/blip2-opt-2.7b-coco" || true

echo "Models downloaded (or already exist)."

echo ""
echo "=========================================="
echo "Download complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "  1. Run Task 1 (Retrieval): bash scripts/sh/task1_retrieval.sh"
echo "  2. Run Task 2 (Captioning): bash scripts/sh/task2_captioning.sh"
echo "  3. Run Task 3 (Analysis): bash scripts/sh/task3_analysis.sh"
