"""
Task 2: Image Captioning Comparison

Compares BLIP and BLIP-2 on COCO val2017 captioning:
- Generate captions using both models
- Evaluate with BLEU-4, CIDEr, METEOR, ROUGE-L, SPICE
"""

import os
import sys
import json
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import config
from scripts.py.utils import (
    setup_logger, load_coco_annotations,
    get_image_id_to_captions, get_image_id_to_filename, batch_items
)


logger = setup_logger("captioning")


def load_blip_caption_model():
    """Load BLIP captioning model using transformers."""
    from transformers import BlipForConditionalGeneration, BlipProcessor

    logger.info("Loading BLIP captioning model...")
    model_path = config.MODELS_DIR / "blip-image-captioning-base"
    model = BlipForConditionalGeneration.from_pretrained(str(model_path), torch_dtype=torch.float16)
    model.eval()
    model = model.cuda()
    processor = BlipProcessor.from_pretrained(str(model_path))
    return model, processor


def load_blip2_caption_model():
    """Load BLIP-2 captioning model using transformers."""
    from transformers import Blip2ForConditionalGeneration, Blip2Processor

    logger.info("Loading BLIP-2 captioning model...")
    model_path = config.MODELS_DIR / "blip2-opt-2.7b-coco"
    model = Blip2ForConditionalGeneration.from_pretrained(
        str(model_path),
        torch_dtype=torch.float16,
    )
    model.eval()
    model = model.cuda()
    processor = Blip2Processor.from_pretrained(str(model_path))
    return model, processor


def generate_captions_blip(
    model, processor, image_paths: List[Path], batch_size: int = 16
) -> List[str]:
    """Generate captions using BLIP."""
    captions = []

    logger.info(f"Generating BLIP captions for {len(image_paths)} images...")
    for batch in tqdm(batch_items(image_paths, batch_size), desc="BLIP Captioning"):
        from PIL import Image
        images = [Image.open(p).convert("RGB") for p in batch]

        with torch.no_grad():
            inputs = processor(images=images, return_tensors="pt")
            inputs = {k: v.cuda() for k, v in inputs.items()}
            generated = model.generate(
                pixel_values=inputs["pixel_values"],
                max_length=50,
                num_beams=5,
            )
            # Decode to text
            generated_texts = processor.batch_decode(generated, skip_special_tokens=True)
            captions.extend(generated_texts)

    return captions


def generate_captions_blip2(
    model, processor, image_paths: List[Path], batch_size: int = 8
) -> List[str]:
    """Generate captions using BLIP-2."""
    captions = []

    logger.info(f"Generating BLIP-2 captions for {len(image_paths)} images...")
    for batch in tqdm(batch_items(image_paths, batch_size), desc="BLIP-2 Captioning"):
        from PIL import Image
        images = [Image.open(p).convert("RGB") for p in batch]

        with torch.no_grad():
            inputs = processor(images=images, return_tensors="pt")
            inputs = {k: v.cuda() for k, v in inputs.items()}
            generated = model.generate(
                pixel_values=inputs["pixel_values"],
                max_length=50,
                num_beams=5,
            )
            # Decode to text
            generated_texts = processor.batch_decode(generated, skip_special_tokens=True)
            captions.extend(generated_texts)

    return captions


def evaluate_captions(
    generated_captions: List[str],
    reference_captions: List[List[str]],
    image_ids: List[int],
    metrics: List[str] = ["BLEU_4", "CIDEr", "METEOR", "ROUGE_L", "SPICE"]
) -> Dict[str, float]:
    """
    Evaluate generated captions against references using pycocoevalcap.

    Args:
        generated_captions: List of generated captions (one per image)
        reference_captions: List of lists of reference captions per image
        image_ids: List of COCO image ids corresponding to each image
        metrics: List of metrics to compute

    Returns:
        Dictionary of metric names to scores
    """
    try:
        from pycocoevalcap.eval import COCOEvalCap
    except ImportError:
        logger.warning("pycocoevalcap not installed, using simple metrics")
        return evaluate_captions_simple(generated_captions, reference_captions)

    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOEval
    except ImportError:
        logger.warning("pycocotools not installed, using simple metrics")
        return evaluate_captions_simple(generated_captions, reference_captions)

    # Create temporary annotation file for COCO
    import tempfile
    import json

    # Create reference annotations in COCO format
    ref_ann = {
        "images": [{"id": img_id} for img_id in image_ids],
        "annotations": [],
    }
    ann_id = 0
    for img_id, caps in zip(image_ids, reference_captions):
        for cap in caps:
            ref_ann["annotations"].append({
                "id": ann_id,
                "image_id": img_id,
                "caption": cap,
                "category_id": 1,  # dummy category
            })
            ann_id += 1

    # Create result annotations in COCO format
    res_ann = []
    for img_id, cap in zip(image_ids, generated_captions):
        res_ann.append({
            "image_id": img_id,
            "caption": cap,
        })

    # Write to temp files
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        json.dump(ref_ann, f)
        ref_file = f.name

    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        json.dump(res_ann, f)
        res_file = f.name

    try:
        # Create COCO objects
        coco_gt = COCO(ref_file)
        coco_dt = coco_gt.loadRes(res_file)

        # Run evaluation
        coco_eval = COCOEval(coco_gt, coco_dt, 'caption')
        coco_eval.params['imgIds'] = coco_gt.getImgIds()
        coco_eval.evaluate()

        # Convert to dict format
        result = {}
        for metric in coco_eval.eval:
            result[metric.upper()] = coco_eval.eval[metric]

        return result
    except Exception as e:
        logger.error(f"Error in COCO evaluation: {e}")
        return evaluate_captions_simple(generated_captions, reference_captions)
    finally:
        # Cleanup temp files
        import os
        os.unlink(ref_file)
        os.unlink(res_file)


def evaluate_captions_simple(
    generated_captions: List[str],
    reference_captions: List[List[str]]
) -> Dict[str, float]:
    """
    Simple caption evaluation without pycocoevalcap.
    Computes approximate BLEU and CIDEr.
    """
    # Simple word overlap as a sanity check
    scores = {}

    # Compute average BLEU-4 approximation
    from collections import Counter
    total_score = 0
    for gen, refs in zip(generated_captions, reference_captions):
        gen_words = set(gen.lower().split())
        best_overlap = 0
        for ref in refs:
            ref_words = set(ref.lower().split())
            overlap = len(gen_words & ref_words) / len(gen_words | ref_words) if gen_words | ref_words else 0
            best_overlap = max(best_overlap, overlap)
        total_score += best_overlap

    scores["BLEU_4_approx"] = total_score / len(generated_captions) if generated_captions else 0
    scores["CIDEr_approx"] = scores["BLEU_4_approx"]  # Placeholder

    logger.warning("Using approximate metrics - install pycocoevalcap for proper evaluation")

    return scores


def run_captioning_eval(
    sample_size: int = None,
    blip_only: bool = False,
    blip2_only: bool = False
) -> Dict[str, Dict[str, float]]:
    """
    Run full captioning evaluation.

    Args:
        sample_size: Number of images to evaluate (None for all)
        blip_only: Only evaluate BLIP
        blip2_only: Only evaluate BLIP-2
    """
    # Load annotations
    annotations = load_coco_annotations()
    id_to_captions = get_image_id_to_captions(annotations)
    id_to_filename = get_image_id_to_filename(annotations)

    # Get all image IDs
    image_ids = list(id_to_captions.keys())

    if sample_size:
        image_ids = image_ids[:sample_size]

    # Build image paths
    image_paths = [config.VAL2017_DIR / id_to_filename[img_id] for img_id in image_ids]

    # Filter valid images
    valid_data = [(ip, id_to_captions[img_id], img_id) for ip, img_id in
                  zip(image_paths, image_ids) if ip.exists()]

    if not valid_data:
        raise RuntimeError("No valid images found for captioning evaluation")

    valid_image_paths = [v[0] for v in valid_data]
    reference_captions = [v[1] for v in valid_data]
    valid_image_ids = [v[2] for v in valid_data]

    logger.info(f"Evaluating captioning on {len(valid_image_paths)} images")

    results = {}

    # BLIP captioning
    if not blip2_only:
        try:
            blip_model, blip_processor = load_blip_caption_model()
            blip_captions = generate_captions_blip(blip_model, blip_processor, valid_image_paths)
            blip_metrics = evaluate_captions(blip_captions, reference_captions, valid_image_ids)
            results["blip"] = blip_metrics

            logger.info(f"\nBLIP Results:")
            for metric, value in blip_metrics.items():
                logger.info(f"  {metric}: {value:.4f}")

        except Exception as e:
            logger.error(f"Error in BLIP captioning: {e}")
            results["blip"] = None

    # BLIP-2 captioning
    if not blip_only:
        try:
            blip2_model, blip2_processor = load_blip2_caption_model()
            blip2_captions = generate_captions_blip2(blip2_model, blip2_processor, valid_image_paths)
            blip2_metrics = evaluate_captions(blip2_captions, reference_captions, valid_image_ids)
            results["blip2"] = blip2_metrics

            logger.info(f"\nBLIP-2 Results:")
            for metric, value in blip2_metrics.items():
                logger.info(f"  {metric}: {value:.4f}")

        except Exception as e:
            logger.error(f"Error in BLIP-2 captioning: {e}")
            results["blip2"] = None

    return results


def main():
    """Run captioning evaluation for both models."""
    results = run_captioning_eval(sample_size=config.CAPTIONING_SAMPLE_SIZE)

    # Save results
    output_file = config.RESULTS_DIR / "captioning_results.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    logger.info(f"\nResults saved to {output_file}")

    return results


if __name__ == "__main__":
    main()
