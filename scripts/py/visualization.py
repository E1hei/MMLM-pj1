"""
Task 3A: Embedding Visualization

Extract and visualize image/text embeddings from different models using:
- PCA
- t-SNE
- UMAP
"""

import os
import sys
import json
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
from typing import Dict, List, Tuple, Optional

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import config
from scripts.py.utils import (
    setup_logger, load_coco_annotations,
    get_image_id_to_captions, get_image_id_to_filename
)


logger = setup_logger("visualization")


def load_model_for_visualization(model_type: str):
    """Load model based on type using transformers."""
    if model_type == "clip":
        from transformers import CLIPModel, CLIPProcessor
        model_name = config.MODEL_CONFIGS["clip"]["name"]
        model = CLIPModel.from_pretrained(model_name)
        model.eval()
        model = model.cuda()
        processor = CLIPProcessor.from_pretrained(model_name)
        return model, processor, "clip"
    elif model_type == "blip_itm":
        from transformers import BlipForImageTextRetrieval, BlipProcessor
        model_path = config.MODELS_DIR / "blip-itm-base-coco"
        model = BlipForImageTextRetrieval.from_pretrained(str(model_path), torch_dtype=torch.float16)
        model.eval()
        model = model.cuda()
        processor = BlipProcessor.from_pretrained(str(model_path))
        return model, processor, "blip"
    elif model_type == "blip2_itm":
        from transformers import Blip2ForImageTextRetrieval, Blip2Processor
        model_path = config.MODELS_DIR / "blip2-itm-vit-g-coco"
        model = Blip2ForImageTextRetrieval.from_pretrained(str(model_path), torch_dtype=torch.float16)
        model.eval()
        model = model.cuda()
        processor = Blip2Processor.from_pretrained(str(model_path))
        return model, processor, "blip2"
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def extract_embeddings_for_visualization(
    model, processor, model_type: str,
    image_paths: List[Path], texts: List[str],
    batch_size: int = 32
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract embeddings for visualization."""
    from PIL import Image

    image_embeddings = []
    text_embeddings = []

    if model_type == "clip":
        # Image embeddings
        for batch in tqdm(image_paths, desc=f"{model_type} image embeddings"):
            img = Image.open(batch).convert("RGB")
            inputs = processor(images=img, return_tensors="pt")
            inputs = {k: v.cuda() for k, v in inputs.items()}
            with torch.no_grad():
                emb = model.get_image_features(**inputs)
                if hasattr(emb, 'pooler_output'):
                    emb = emb.pooler_output
                emb = emb / emb.norm(dim=-1, keepdim=True)
            image_embeddings.append(emb.cpu().numpy())

        # Text embeddings
        for text in tqdm(texts, desc=f"{model_type} text embeddings"):
            inputs = processor(text=[text], return_tensors="pt")
            inputs = {k: v.cuda() for k, v in inputs.items()}
            with torch.no_grad():
                emb = model.get_text_features(**inputs)
                if hasattr(emb, 'pooler_output'):
                    emb = emb.pooler_output
                emb = emb / emb.norm(dim=-1, keepdim=True)
            text_embeddings.append(emb.cpu().numpy())

    elif model_type == "blip":
        # Image embeddings via vision_model
        for batch in tqdm(image_paths, desc=f"{model_type} image embeddings"):
            img = Image.open(batch).convert("RGB")
            inputs = processor(images=img, return_tensors="pt")
            inputs = {k: v.cuda() for k, v in inputs.items()}
            with torch.no_grad():
                vision_outputs = model.vision_model(inputs['pixel_values'])
                emb = vision_outputs.pooler_output
                if hasattr(model, 'vision_proj') and model.vision_proj is not None:
                    emb = model.vision_proj(emb)
                emb = emb / emb.norm(dim=-1, keepdim=True)
            image_embeddings.append(emb.cpu().numpy())

        # Text embeddings via text_encoder
        for text in tqdm(texts, desc=f"{model_type} text embeddings"):
            inputs = processor(text=[text], return_tensors="pt")
            inputs = {k: v.cuda() for k, v in inputs.items()}
            with torch.no_grad():
                text_outputs = model.text_encoder(
                    input_ids=inputs['input_ids'],
                    attention_mask=inputs.get('attention_mask', None),
                    output_hidden_states=True,
                    return_dict=True
                )
                emb = text_outputs.last_hidden_state[:, 0, :]
                if hasattr(model, 'text_proj') and model.text_proj is not None:
                    emb = model.text_proj(emb)
                emb = emb / emb.norm(dim=-1, keepdim=True)
            text_embeddings.append(emb.cpu().numpy())

    elif model_type == "blip2":
        # Image embeddings via vision_model + Q-Former
        for batch in tqdm(image_paths, desc=f"{model_type} image embeddings"):
            img = Image.open(batch).convert("RGB")
            inputs = processor(images=img, return_tensors="pt")
            inputs = {k: v.cuda() for k, v in inputs.items()}
            with torch.no_grad():
                vision_outputs = model.vision_model(inputs['pixel_values'])
                image_embeds_raw = vision_outputs.last_hidden_state
                image_attention_mask = torch.ones(
                    image_embeds_raw.size()[:-1], dtype=torch.long, device=image_embeds_raw.device
                )
                query_tokens = model.query_tokens.expand(image_embeds_raw.shape[0], -1, -1)
                query_outputs = model.qformer(
                    query_embeds=query_tokens,
                    encoder_hidden_states=image_embeds_raw,
                    encoder_attention_mask=image_attention_mask,
                )
                image_embeds = model.vision_projection(query_outputs.last_hidden_state)
                emb = image_embeds.mean(dim=1)
                emb = torch.nn.functional.normalize(emb, dim=-1)
            image_embeddings.append(emb.cpu().numpy())

        # Text embeddings via Q-Former with image context
        for i, text in enumerate(tqdm(texts, desc=f"{model_type} text embeddings")):
            inputs = processor(text=[text], return_tensors="pt")
            inputs = {k: v.cuda() for k, v in inputs.items()}
            with torch.no_grad():
                # Get image context for this text
                img = Image.open(image_paths[i]).convert("RGB")
                img_inputs = processor(images=img, return_tensors="pt")
                img_inputs = {k: v.cuda() for k, v in img_inputs.items()}
                vision_outputs = model.vision_model(img_inputs['pixel_values'])
                image_embeds = vision_outputs.last_hidden_state
                image_attention_mask = torch.ones(
                    image_embeds.shape[:2], dtype=torch.long, device=image_embeds.device
                )
                query_embeds = model.embeddings(input_ids=inputs['input_ids'])
                text_outputs = model.qformer(
                    query_embeds=query_embeds,
                    query_length=0,
                    attention_mask=inputs.get('attention_mask', None),
                    encoder_hidden_states=image_embeds,
                    encoder_attention_mask=image_attention_mask,
                )
                text_emb = text_outputs.last_hidden_state[:, 0, :]
                text_emb = model.text_projection(text_emb)
                text_emb = torch.nn.functional.normalize(text_emb, dim=-1)
            text_embeddings.append(text_emb.cpu().numpy())

    return np.vstack(image_embeddings), np.vstack(text_embeddings)


def apply_pca(
    image_embs: np.ndarray, text_embs: np.ndarray, n_components: int = 2
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply PCA for dimensionality reduction."""
    from sklearn.decomposition import PCA

    # Combine embeddings
    all_embs = np.vstack([image_embs, text_embs])

    # Fit PCA
    pca = PCA(n_components=n_components)
    reduced = pca.fit_transform(all_embs)

    n_images = len(image_embs)
    return reduced[:n_images], reduced[n_images:]


def apply_tsne(
    image_embs: np.ndarray, text_embs: np.ndarray,
    n_components: int = 2, perplexity: int = 30
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply t-SNE for dimensionality reduction."""
    from sklearn.manifold import TSNE

    # Combine embeddings
    all_embs = np.vstack([image_embs, text_embs])

    # Fit t-SNE
    tsne = TSNE(n_components=n_components, perplexity=perplexity, random_state=42)
    reduced = tsne.fit_transform(all_embs)

    n_images = len(image_embs)
    return reduced[:n_images], reduced[n_images:]


def apply_umap(
    image_embs: np.ndarray, text_embs: np.ndarray,
    n_components: int = 2, n_neighbors: int = 15
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply UMAP for dimensionality reduction."""
    try:
        import umap
    except ImportError:
        logger.warning("UMAP not installed, falling back to t-SNE")
        return apply_tsne(image_embs, text_embs, n_components)

    # Combine embeddings
    all_embs = np.vstack([image_embs, text_embs])

    # Fit UMAP
    reducer = umap.UMAP(n_components=n_components, n_neighbors=n_neighbors, random_state=42)
    reduced = reducer.fit_transform(all_embs)

    n_images = len(image_embs)
    return reduced[:n_images], reduced[n_images:]


def plot_embeddings(
    image_coords: np.ndarray,
    text_coords: np.ndarray,
    image_labels: Optional[List[str]] = None,
    text_labels: Optional[List[str]] = None,
    title: str = "Embedding Visualization",
    output_path: Path = None
):
    """Plot image and text embeddings in 2D."""
    import matplotlib.pyplot as plt

    plt.figure(figsize=(12, 8))

    # Plot images
    plt.scatter(
        image_coords[:, 0], image_coords[:, 1],
        c='blue', alpha=0.5, s=30, label='Images', marker='o'
    )

    # Plot texts
    plt.scatter(
        text_coords[:, 0], text_coords[:, 1],
        c='red', alpha=0.5, s=30, label='Texts', marker='x'
    )

    plt.title(title)
    plt.xlabel("Dimension 1")
    plt.ylabel("Dimension 2")
    plt.legend()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved visualization to {output_path}")

    plt.close()


def analyze_embedding_space(
    image_embs: np.ndarray, text_embs: np.ndarray,
    image_ids: List[int], texts: List[str]
) -> Dict[str, any]:
    """
    Analyze the embedding space structure.

    Returns statistics about:
    - Whether matching image-text pairs are close
    - Whether modalities are well-separated or mixed
    - Cluster structure
    """
    from sklearn.metrics.pairwise import cosine_similarity

    results = {}

    # Compute cosine similarity between matching pairs
    matching_sims = []
    for i in range(min(len(image_embs), len(text_embs))):
        img_emb = image_embs[i] / np.linalg.norm(image_embs[i])
        txt_emb = text_embs[i] / np.linalg.norm(text_embs[i])
        sim = np.dot(img_emb, txt_emb)
        matching_sims.append(sim)

    results["mean_matching_similarity"] = float(np.mean(matching_sims))
    results["std_matching_similarity"] = float(np.std(matching_sims))

    # Check modality mixing
    # If well-mixed, the average distance between image-to-image and text-to-text
    # should be similar to image-to-text distance
    n_samples = min(100, len(image_embs))
    img_sims = []
    txt_sims = []
    cross_sims = []

    for i in range(n_samples):
        for j in range(i + 1, n_samples):
            img_sims.append(np.dot(image_embs[i], image_embs[j]))
            txt_sims.append(np.dot(text_embs[i], text_embs[j]))
            cross_sims.append(np.dot(image_embs[i], text_embs[j]))

    results["mean_image_image_similarity"] = float(np.mean(img_sims)) if img_sims else 0
    results["mean_text_text_similarity"] = float(np.mean(txt_sims)) if txt_sims else 0
    results["mean_cross_modality_similarity"] = float(np.mean(cross_sims)) if cross_sims else 0

    return results


def run_visualization(
    model_type: str = "clip",
    sample_size: int = None,
    method: str = "tsne"
) -> Dict:
    """
    Run embedding visualization for a specific model.

    Args:
        model_type: "clip", "blip_itm", or "blip2_itm"
        sample_size: Number of samples to visualize
        method: "pca", "tsne", or "umap"
    """
    # Load annotations
    annotations = load_coco_annotations()
    id_to_captions = get_image_id_to_captions(annotations)
    id_to_filename = get_image_id_to_filename(annotations)

    # Get image IDs
    image_ids = list(id_to_captions.keys())
    if sample_size:
        image_ids = image_ids[:sample_size]

    # Build data
    image_paths = [config.VAL2017_DIR / id_to_filename[img_id] for img_id in image_ids]
    texts = [id_to_captions[img_id][0] for img_id in image_ids]  # Use first caption

    # Filter valid
    valid_data = [(p, t, iid) for p, t, iid in zip(image_paths, texts, image_ids)
                  if p.exists()]
    image_paths = [v[0] for v in valid_data]
    texts = [v[1] for v in valid_data]
    image_ids = [v[2] for v in valid_data]

    logger.info(f"Running visualization for {len(image_paths)} image-text pairs")

    # Load model and extract embeddings
    model, processor, model_name = load_model_for_visualization(model_type)
    image_embs, text_embs = extract_embeddings_for_visualization(
        model, processor, model_name, image_paths, texts
    )

    # Reduce dimensions
    if method == "pca":
        img_coords, txt_coords = apply_pca(image_embs, text_embs)
    elif method == "tsne":
        img_coords, txt_coords = apply_tsne(image_embs, text_embs)
    elif method == "umap":
        img_coords, txt_coords = apply_umap(image_embs, text_embs)
    else:
        raise ValueError(f"Unknown method: {method}")

    # Analyze embedding space
    analysis = analyze_embedding_space(image_embs, text_embs, image_ids, texts)

    # Plot
    output_path = config.RESULTS_DIR / f"{model_type}_{method}_visualization.png"
    plot_embeddings(
        img_coords, txt_coords,
        title=f"{model_type.upper()} Embedding Visualization ({method.upper()})",
        output_path=output_path
    )

    results = {
        "model_type": model_type,
        "method": method,
        "sample_size": len(image_paths),
        "analysis": analysis,
        "output_path": str(output_path)
    }

    return results


def main():
    """Run visualization for all models."""
    results = {}
    sample_size = config.VISUALIZATION_SAMPLE_SIZE

    for model_type in ["clip", "blip_itm", "blip2_itm"]:
        for method in ["tsne", "pca"]:
            logger.info(f"\n{'='*60}")
            logger.info(f"Visualizing {model_type} with {method}...")
            logger.info(f"{'='*60}")

            try:
                result = run_visualization(model_type, sample_size, method)
                results[f"{model_type}_{method}"] = result

                logger.info(f"\nAnalysis for {model_type}_{method}:")
                for key, value in result["analysis"].items():
                    logger.info(f"  {key}: {value:.4f}")

            except Exception as e:
                logger.error(f"Error visualizing {model_type} with {method}: {e}")

    # Save results
    output_file = config.RESULTS_DIR / "visualization_results.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    logger.info(f"\nResults saved to {output_file}")

    return results


if __name__ == "__main__":
    main()
