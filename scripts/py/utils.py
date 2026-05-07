"""
Utility functions for PJ1.
"""

import sys
import json
import logging
from pathlib import Path
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import config


def setup_logger(name: str, level=logging.INFO) -> logging.Logger:
    """Setup logger with consistent formatting."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def load_coco_annotations() -> dict:
    """Load COCO val2017 annotations."""
    caption_file = config.CAPTIONS_FILE
    if not caption_file.exists():
        raise FileNotFoundError(
            f"Caption file not found: {caption_file}. "
            "Please run download.sh first."
        )
    with open(caption_file, 'r') as f:
        annotations = json.load(f)
    return annotations


def get_image_id_to_captions(annotations: dict) -> dict:
    """Build mapping from image_id to its captions."""
    id_to_captions = {}
    for ann in annotations['annotations']:
        img_id = ann['image_id']
        if img_id not in id_to_captions:
            id_to_captions[img_id] = []
        id_to_captions[img_id].append(ann['caption'])
    return id_to_captions


def get_image_id_to_filename(annotations: dict) -> dict:
    """Build mapping from image_id to filename."""
    id_to_filename = {}
    for img in annotations['images']:
        id_to_filename[img['id']] = img['file_name']
    return id_to_filename


def batch_items(items, batch_size: int):
    """Yield successive batched chunks from items."""
    for i in range(0, len(items), batch_size):
        yield items[i:i + batch_size]
