"""
PJ1 Configuration
Configures paths and parameters for the multimodal alignment comparison project.
"""

import os
from pathlib import Path

# Project root
PROJECT_ROOT = Path(__file__).parent.absolute()

# Paths
MODELS_DIR = PROJECT_ROOT / "models"
DATASETS_DIR = PROJECT_ROOT / "datasets"
VAL2017_DIR = DATASETS_DIR / "val2017"
ANNOTATIONS_DIR = DATASETS_DIR / "annotations"
RESULTS_DIR = PROJECT_ROOT / "results"

# COCO annotation file
CAPTIONS_FILE = ANNOTATIONS_DIR / "captions_val2017.json"

# Retrieval evaluation parameters
RETRIEVAL_K_VALUES = [1, 5, 10]

# Captioning evaluation parameters
CAPTIONING_SAMPLE_SIZE = 1000  # Number of images for captioning evaluation

# Visualization parameters
VISUALIZATION_SAMPLE_SIZE = 500  # Number of image-text pairs for visualization
VISUALIZATION_METHODS = ["pca", "tsne", "umap"]  # Supported: pca, tsne, umap

# Model names (for loading via LAVIS or Transformers)
MODEL_CONFIGS = {
    "clip": {
        "type": "contrastive",
        "name": "openai-mirror/clip-vit-base-patch32",  # Use modelscope mirror
    },
    "blip_itm": {
        "type": "matching",
        "name": "thomas/blip-itm-base-coco",  # COCO-finetuned version
    },
    "blip2_itm": {
        "type": "projection",
        "name": "Salesforce/blip2-itm-vit-g-coco",
    },
    "blip_caption": {
        "type": "captioning",
        "name": "Salesforce/blip-image-captioning-base",
    },
    "blip2_caption": {
        "type": "captioning",
        "name": "Salesforce/blip2-opt-2.7b-coco",
    },
}

# Create directories if they don't exist
for dir_path in [MODELS_DIR, DATASETS_DIR, RESULTS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)
