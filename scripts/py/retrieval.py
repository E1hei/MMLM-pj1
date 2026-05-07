"""
Task 1: Image-Text Retrieval Evaluation

Compares three alignment paradigms on COCO val2017:
- Contrastive: CLIP / OpenCLIP
- Matching: BLIP (ITM)
- Projection/Query-based: BLIP-2 (Q-Former)
"""

import os
import sys
import json
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import config
from scripts.py.utils import (
    setup_logger, load_coco_annotations,
    get_image_id_to_captions, get_image_id_to_filename, batch_items
)


logger = setup_logger("retrieval")


def load_clip_model():
    """Load CLIP model for contrastive alignment."""
    from transformers import CLIPModel, CLIPProcessor

    logger.info("Loading CLIP model...")
    model_name = config.MODEL_CONFIGS["clip"]["name"]
    model = CLIPModel.from_pretrained(model_name)
    processor = CLIPProcessor.from_pretrained(model_name)
    model.eval()
    model = model.cuda()
    return model, processor


def load_blip_itm_model():
    """Load BLIP model for matching-based alignment using transformers."""
    from transformers import BlipForImageTextRetrieval, BlipProcessor
    import torch

    logger.info("Loading BLIP ITM model...")
    model_path = config.MODELS_DIR / "blip-itm-base-coco"
    # Use weights_only=False for older pytorch_model.bin format
    model = BlipForImageTextRetrieval.from_pretrained(
        str(model_path),
        torch_dtype=torch.float16,
    )
    model.eval()
    model = model.cuda()
    processor = BlipProcessor.from_pretrained(str(model_path))
    return model, processor


def load_blip2_itm_model():
    """Load BLIP-2 model for projection/query-based alignment using transformers."""
    from transformers import Blip2ForImageTextRetrieval, Blip2Processor

    logger.info("Loading BLIP-2 ITM model...")
    model_path = config.MODELS_DIR / "blip2-itm-vit-g-coco"
    model = Blip2ForImageTextRetrieval.from_pretrained(str(model_path))
    model.eval()
    model = model.cuda()
    processor = Blip2Processor.from_pretrained(str(model_path))
    return model, processor


def extract_clip_embeddings(
    model, processor, image_paths: List[Path], texts: List[str], batch_size: int = 32
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract CLIP image and text embeddings."""
    image_embeddings = []
    text_embeddings = []

    # Image embeddings
    logger.info(f"Extracting CLIP image embeddings for {len(image_paths)} images...")
    for batch in tqdm(batch_items(image_paths, batch_size), desc="Images"):
        from PIL import Image
        images = [Image.open(p).convert("RGB") for p in batch]
        inputs = processor(images=images, return_tensors="pt", padding=True)
        inputs = {k: v.cuda() for k, v in inputs.items()}

        with torch.no_grad():
            # transformers 4.45 returns tensor directly
            image_emb = model.get_image_features(**inputs)
            if hasattr(image_emb, 'pooler_output'):
                image_emb = image_emb.pooler_output
            image_emb = image_emb / image_emb.norm(dim=-1, keepdim=True)
        image_embeddings.append(image_emb.cpu().numpy())

    # Text embeddings
    logger.info(f"Extracting CLIP text embeddings for {len(texts)} texts...")
    for batch in tqdm(batch_items(texts, batch_size), desc="Texts"):
        inputs = processor(text=batch, return_tensors="pt", padding=True)
        inputs = {k: v.cuda() for k, v in inputs.items()}

        with torch.no_grad():
            text_emb = model.get_text_features(**inputs)
            if hasattr(text_emb, 'pooler_output'):
                text_emb = text_emb.pooler_output
            text_emb = text_emb / text_emb.norm(dim=-1, keepdim=True)
        text_embeddings.append(text_emb.cpu().numpy())

    return np.vstack(image_embeddings), np.vstack(text_embeddings)


def extract_blip_itm_embeddings(
    model, processor, image_paths: List[Path], texts: List[str], batch_size: int = 32
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract BLIP image and text embeddings using vision_model and text_encoder."""
    from PIL import Image
    image_embeddings = []
    text_embeddings = []

    # Image embeddings via vision_model
    logger.info(f"Extracting BLIP image embeddings for {len(image_paths)} images...")
    for batch in tqdm(batch_items(image_paths, batch_size), desc="Images"):
        images = [Image.open(p).convert("RGB") for p in batch]
        inputs = processor(images=images, return_tensors="pt", padding=True)
        inputs = {k: v.cuda() for k, v in inputs.items()}

        with torch.no_grad():
            # Use vision_model directly
            vision_outputs = model.vision_model(**inputs)
            image_emb = vision_outputs.pooler_output
            # Apply vision_projection if exists
            if hasattr(model, 'vision_proj') and model.vision_proj is not None:
                image_emb = model.vision_proj(image_emb)
            image_emb = image_emb / image_emb.norm(dim=-1, keepdim=True)
        image_embeddings.append(image_emb.cpu().numpy())

    # Text embeddings via text_encoder
    logger.info(f"Extracting BLIP text embeddings for {len(texts)} texts...")
    for batch in tqdm(batch_items(texts, batch_size), desc="Texts"):
        inputs = processor(text=batch, return_tensors="pt", padding=True)
        inputs = {k: v.cuda() for k, v in inputs.items()}

        with torch.no_grad():
            # Use text_encoder directly, get hidden states
            text_outputs = model.text_encoder(
                input_ids=inputs['input_ids'],
                attention_mask=inputs.get('attention_mask', None),
                output_hidden_states=True,
                return_dict=True
            )
            # Use CLS token (first token)
            text_emb = text_outputs.last_hidden_state[:, 0, :]
            # Apply text_projection if exists
            if hasattr(model, 'text_proj') and model.text_proj is not None:
                text_emb = model.text_proj(text_emb)
            text_emb = text_emb / text_emb.norm(dim=-1, keepdim=True)
        text_embeddings.append(text_emb.cpu().numpy())

    return np.vstack(image_embeddings), np.vstack(text_embeddings)


def extract_blip2_itm_embeddings(
    model, processor, image_paths: List[Path], texts: List[str], batch_size: int = 32
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract BLIP-2 image and text embeddings using Q-Former.

    BLIP-2 uses Q-Former to bridge vision and language modalities.
    Image embeddings: vision_output -> Q-Former (with query_tokens) -> vision_projection
    Text embeddings: text -> embeddings -> Q-Former (with image context) -> text_projection
    """
    from PIL import Image
    image_embeddings = []
    text_embeddings = []

    # Pre-compute all image embeddings first
    logger.info(f"Extracting BLIP-2 image embeddings for {len(image_paths)} images...")
    for batch in tqdm(batch_items(image_paths, batch_size), desc="Images"):
        images = [Image.open(p).convert("RGB") for p in batch]
        inputs = processor(images=images, return_tensors="pt", padding=True)
        inputs = {k: v.cuda() for k, v in inputs.items()}

        with torch.no_grad():
            # Get vision outputs
            vision_outputs = model.vision_model(inputs['pixel_values'])
            image_embeds_raw = vision_outputs.last_hidden_state  # [B, 257, 1408]
            image_attention_mask = torch.ones(
                image_embeds_raw.size()[:-1], dtype=torch.long, device=image_embeds_raw.device
            )

            # Use query_tokens to extract image features via Q-Former
            query_tokens = model.query_tokens.expand(image_embeds_raw.shape[0], -1, -1)
            query_outputs = model.qformer(
                query_embeds=query_tokens,
                encoder_hidden_states=image_embeds_raw,
                encoder_attention_mask=image_attention_mask,
            )
            # Q-Former output: [B, 32, 768]
            image_embeds = model.vision_projection(query_outputs.last_hidden_state)  # [B, 32, 256]
            # Average over query tokens to get single image embedding
            image_emb = image_embeds.mean(dim=1)  # [B, 256]
            image_emb = torch.nn.functional.normalize(image_emb, dim=-1)
        image_embeddings.append(image_emb.cpu().numpy())

    # For BLIP-2, text embedding requires image context (joint model)
    # We pair each text with its corresponding image for text embedding
    logger.info(f"Extracting BLIP-2 text embeddings (image-conditioned) for {len(texts)} texts...")
    for i, batch in enumerate(tqdm(batch_items(texts, batch_size), desc="Texts")):
        # Get corresponding image batch for context
        start_idx = i * batch_size
        end_idx = min(start_idx + batch_size, len(image_paths))
        img_batch_paths = image_paths[start_idx:end_idx]
        images = [Image.open(p).convert("RGB") for p in img_batch_paths]
        img_inputs = processor(images=images, return_tensors="pt", padding=True)
        img_inputs = {k: v.cuda() for k, v in img_inputs.items()}

        inputs = processor(text=list(batch), return_tensors="pt", padding=True)
        inputs = {k: v.cuda() for k, v in inputs.items()}

        with torch.no_grad():
            # Get image context
            vision_outputs = model.vision_model(img_inputs['pixel_values'])
            image_embeds = vision_outputs.last_hidden_state  # [B, 257, 1408]
            image_attention_mask = torch.ones(
                image_embeds.shape[:2], dtype=torch.long, device=image_embeds.device
            )

            # Get text embeddings via embeddings + Q-Former with image context
            query_embeds = model.embeddings(input_ids=inputs['input_ids'])
            # Use query_length=0 to process text without query tokens
            text_outputs = model.qformer(
                query_embeds=query_embeds,
                query_length=0,
                attention_mask=inputs.get('attention_mask', None),
                encoder_hidden_states=image_embeds,
                encoder_attention_mask=image_attention_mask,
            )
            # Use CLS token (first token) as text representation
            text_emb = text_outputs.last_hidden_state[:, 0, :]  # [B, 768]
            # Apply text_projection
            text_emb = model.text_projection(text_emb)  # [B, 256]
            text_emb = torch.nn.functional.normalize(text_emb, dim=-1)
        text_embeddings.append(text_emb.cpu().numpy())

    return np.vstack(image_embeddings), np.vstack(text_embeddings)


def compute_similarity_matrix(
    image_embs: np.ndarray, text_embs: np.ndarray
) -> np.ndarray:
    """Compute cosine similarity matrix between images and texts."""
    # Normalize
    image_embs = image_embs / np.linalg.norm(image_embs, axis=1, keepdims=True)
    text_embs = text_embs / np.linalg.norm(text_embs, axis=1, keepdims=True)
    # Cosine similarity
    return np.dot(image_embs, text_embs.T)


def compute_recall_at_k(
    similarity_matrix: np.ndarray,
    k_values: List[int] = [1, 5, 10]
) -> Dict[str, float]:
    """
    Compute Recall@K for both text-to-image and image-to-text retrieval.

    similarity_matrix: shape (n_images, n_texts)
        Each row corresponds to an image, columns to texts.
    """
    n_images, n_texts = similarity_matrix.shape
    results = {}

    # Text-to-Image: for each text, find top-k images
    # Ground truth: text i should match image i (for COCO)
    text_to_image_recalls = {k: 0 for k in k_values}
    for text_idx in range(n_texts):
        sorted_indices = np.argsort(-similarity_matrix[:, text_idx])
        for k in k_values:
            if text_idx in sorted_indices[:k]:
                text_to_image_recalls[k] += 1

    for k in k_values:
        results[f"text_to_image_recall@{k}"] = text_to_image_recalls[k] / n_texts

    # Image-to-Text: for each image, find top-k texts
    image_to_text_recalls = {k: 0 for k in k_values}
    for img_idx in range(n_images):
        sorted_indices = np.argsort(-similarity_matrix[img_idx, :])
        for k in k_values:
            if img_idx in sorted_indices[:k]:
                image_to_text_recalls[k] += 1

    for k in k_values:
        results[f"image_to_text_recall@{k}"] = image_to_text_recalls[k] / n_images

    return results


def run_retrieval_eval(model_type: str = "clip") -> Dict[str, float]:
    """
    Run full retrieval evaluation for a specific model type.

    Args:
        model_type: "clip", "blip_itm", or "blip2_itm"

    Returns:
        Dictionary of retrieval metrics
    """
    # Load annotations
    annotations = load_coco_annotations()
    id_to_captions = get_image_id_to_captions(annotations)
    id_to_filename = get_image_id_to_filename(annotations)

    # Get all image IDs (limit for faster testing if needed)
    image_ids = list(id_to_captions.keys())

    # Build image paths and texts (use first caption per image for efficiency)
    image_paths = [config.VAL2017_DIR / id_to_filename[img_id] for img_id in image_ids]
    texts = [id_to_captions[img_id][0] for img_id in image_ids]

    # Verify images exist
    valid_indices = [i for i, p in enumerate(image_paths) if p.exists()]
    image_paths = [image_paths[i] for i in valid_indices]
    texts = [texts[i] for i in valid_indices]
    image_ids = [image_ids[i] for i in valid_indices]

    logger.info(f"Found {len(image_paths)} valid images for retrieval evaluation")

    # Load model and extract embeddings
    if model_type == "clip":
        model, processor = load_clip_model()
        image_embs, text_embs = extract_clip_embeddings(
            model, processor, image_paths, texts
        )
    elif model_type == "blip_itm":
        model, processor = load_blip_itm_model()
        image_embs, text_embs = extract_blip_itm_embeddings(model, processor, image_paths, texts)
    elif model_type == "blip2_itm":
        model, processor = load_blip2_itm_model()
        image_embs, text_embs = extract_blip2_itm_embeddings(model, processor, image_paths, texts)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    # Compute similarity matrix
    sim_matrix = compute_similarity_matrix(image_embs, text_embs)

    # Compute recall metrics
    results = compute_recall_at_k(sim_matrix, config.RETRIEVAL_K_VALUES)

    return results


def main():
    """Run retrieval evaluation for all three model types."""
    results = {}

    for model_type in ["clip", "blip_itm", "blip2_itm"]:
        logger.info(f"\n{'='*60}")
        logger.info(f"Evaluating {model_type} retrieval...")
        logger.info(f"{'='*60}")

        try:
            metrics = run_retrieval_eval(model_type)
            results[model_type] = metrics

            logger.info(f"\n{model_type.upper()} Results:")
            for metric, value in metrics.items():
                logger.info(f"  {metric}: {value:.4f}")

        except Exception as e:
            logger.error(f"Error evaluating {model_type}: {e}")
            results[model_type] = None

    # Save results
    output_file = config.RESULTS_DIR / "retrieval_results.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    logger.info(f"\nResults saved to {output_file}")

    return results


if __name__ == "__main__":
    main()
