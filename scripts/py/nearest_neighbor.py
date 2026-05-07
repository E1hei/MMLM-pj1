"""
Task 3B: Nearest-Neighbor Case Study

Analyzes:
- Given image, find nearest texts
- Given text, find nearest images
- Model bias towards main objects vs attributes/relations
- Hard negative analysis
"""

import os
import sys
import json
import torch
import numpy as np
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm
from typing import Dict, List, Tuple, Set
from collections import Counter

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import config
from scripts.py.utils import (
    setup_logger, load_coco_annotations,
    get_image_id_to_captions, get_image_id_to_filename
)


logger = setup_logger("nearest_neighbor")


def load_model_for_nn(model_type: str):
    """Load model for nearest neighbor analysis using transformers."""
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


def extract_embeddings_nn(
    model, processor, model_type: str,
    image_paths: List[Path], texts: List[str],
    batch_size: int = 32
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract embeddings for nearest neighbor analysis."""
    from PIL import Image

    image_embeddings = []
    text_embeddings = []

    if model_type == "clip":
        for batch_paths in tqdm(list(batch_items(image_paths, batch_size)),
                                desc=f"{model_type} images"):
            images = [Image.open(p).convert("RGB") for p in batch_paths]
            inputs = processor(images=images, return_tensors="pt", padding=True)
            inputs = {k: v.cuda() for k, v in inputs.items()}
            with torch.no_grad():
                emb = model.get_image_features(**inputs)
                if hasattr(emb, 'pooler_output'):
                    emb = emb.pooler_output
                emb = emb / emb.norm(dim=-1, keepdim=True)
            image_embeddings.append(emb.cpu().numpy())

        for batch_texts in tqdm(list(batch_items(texts, batch_size)),
                                desc=f"{model_type} texts"):
            inputs = processor(text=batch_texts, return_tensors="pt", padding=True, truncation=True)
            inputs = {k: v.cuda() for k, v in inputs.items()}
            with torch.no_grad():
                emb = model.get_text_features(**inputs)
                if hasattr(emb, 'pooler_output'):
                    emb = emb.pooler_output
                emb = emb / emb.norm(dim=-1, keepdim=True)
            text_embeddings.append(emb.cpu().numpy())

    elif model_type == "blip":
        for batch_paths in tqdm(list(batch_items(image_paths, batch_size)),
                                desc=f"{model_type} images"):
            images = [Image.open(p).convert("RGB") for p in batch_paths]
            inputs = processor(images=images, return_tensors="pt", padding=True)
            inputs = {k: v.cuda() for k, v in inputs.items()}
            with torch.no_grad():
                vision_outputs = model.vision_model(inputs['pixel_values'])
                emb = vision_outputs.pooler_output
                if hasattr(model, 'vision_proj') and model.vision_proj is not None:
                    emb = model.vision_proj(emb)
                emb = emb / emb.norm(dim=-1, keepdim=True)
            image_embeddings.append(emb.cpu().numpy())

        for batch_texts in tqdm(list(batch_items(texts, batch_size)),
                                desc=f"{model_type} texts"):
            inputs = processor(text=batch_texts, return_tensors="pt", padding=True, truncation=True)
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
        for batch_paths in tqdm(list(batch_items(image_paths, batch_size)),
                                desc=f"{model_type} images"):
            images = [Image.open(p).convert("RGB") for p in batch_paths]
            inputs = processor(images=images, return_tensors="pt", padding=True)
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

        for i, batch_texts in enumerate(tqdm(list(batch_items(texts, batch_size)),
                                desc=f"{model_type} texts")):
            inputs = processor(text=batch_texts, return_tensors="pt", padding=True, truncation=True)
            inputs = {k: v.cuda() for k, v in inputs.items()}
            with torch.no_grad():
                # Get image context for these texts
                start_idx = i * batch_size
                end_idx = min(start_idx + batch_size, len(image_paths))
                img_batch_paths = image_paths[start_idx:end_idx]
                images = [Image.open(p).convert("RGB") for p in img_batch_paths]
                img_inputs = processor(images=images, return_tensors="pt", padding=True)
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


def batch_items(items, batch_size: int):
    """Yield batches."""
    for i in range(0, len(items), batch_size):
        yield items[i:i + batch_size]


def find_nearest_texts_to_image(
    image_idx: int,
    image_embs: np.ndarray,
    text_embs: np.ndarray,
    texts: List[str],
    k: int = 5
) -> List[Tuple[int, str, float]]:
    """Find k nearest texts to a given image."""
    img_emb = image_embs[image_idx]
    similarities = np.dot(text_embs, img_emb)
    sorted_indices = np.argsort(-similarities)
    return [(i, texts[i], similarities[i]) for i in sorted_indices[:k]]


def find_nearest_images_to_text(
    text_idx: int,
    image_embs: np.ndarray,
    text_embs: np.ndarray,
    image_paths: List[Path],
    k: int = 5
) -> List[Tuple[int, Path, float]]:
    """Find k nearest images to a given text."""
    txt_emb = text_embs[text_idx]
    similarities = np.dot(image_embs, txt_emb)
    sorted_indices = np.argsort(-similarities)
    return [(i, image_paths[i], similarities[i]) for i in sorted_indices[:k]]


def extract_keywords(text: str) -> Set[str]:
    """Extract keywords from text for analysis."""
    # Simple keyword extraction (nouns, adjectives, verbs)
    stopwords = {'a', 'an', 'the', 'is', 'are', 'was', 'were', 'in', 'on', 'at',
                 'to', 'for', 'of', 'with', 'by', 'and', 'or', 'but', 'from'}
    words = text.lower().split()
    return set(w for w in words if w not in stopwords and len(w) > 2)


def analyze_main_object_bias(
    nearest_results: List[Tuple[int, str, float]],
    query_text: str = None
) -> Dict[str, any]:
    """Analyze if model over-relies on main object recognition."""
    keywords_list = [extract_keywords(text) for _, text, _ in nearest_results]
    query_keywords = extract_keywords(query_text) if query_text else None

    # Find common keywords across nearest neighbors
    if keywords_list:
        common_keywords = Counter()
        for kw_set in keywords_list:
            common_keywords.update(kw_set)

        most_common = common_keywords.most_common(10)
    else:
        most_common = []

    return {
        "top_keywords_in_neighbors": most_common,
        "query_keywords": list(query_keywords) if query_keywords else []
    }


def analyze_attribute_neglect(
    nearest_results: List[Tuple[int, str, float]],
    attribute_words: List[str]
) -> Dict[str, float]:
    """
    Analyze if model neglects attributes like color, size, etc.

    Args:
        nearest_results: List of (idx, text, sim) tuples
        attribute_words: List of attribute words to check (e.g., color, size)
    """
    attribute_found_count = 0
    for _, text, _ in nearest_results:
        text_lower = text.lower()
        for attr in attribute_words:
            if attr in text_lower:
                attribute_found_count += 1
                break

    return {
        "attribute_presence_ratio": attribute_found_count / len(nearest_results),
        "attribute_words_checked": attribute_words
    }


def analyze_hard_negatives(
    query_idx: int,
    is_image_query: bool,
    all_embs: np.ndarray,
    texts: List[str],
    k: int = 10
) -> Dict[str, any]:
    """
    Analyze if semantically similar but incorrect pairs are pulled close.

    Args:
        query_idx: Index of query
        is_image_query: True if query is image, False if text
        all_embs: All embeddings
        texts: All texts
        k: Number of nearest neighbors to analyze
    """
    query_emb = all_embs[query_idx:query_idx+1]
    similarities = np.dot(all_embs, query_emb.T).flatten()
    sorted_indices = np.argsort(-similarities)[1:k+1]  # Exclude self

    # Analyze semantic similarity of neighbors to query
    query_keywords = extract_keywords(texts[query_idx]) if query_idx < len(texts) else set()

    neighbor_diversities = []
    for neighbor_idx in sorted_indices:
        if neighbor_idx < len(texts):
            neighbor_keywords = extract_keywords(texts[neighbor_idx])
            overlap = len(query_keywords & neighbor_keywords)
            total = len(query_keywords | neighbor_keywords)
            jaccard = overlap / total if total > 0 else 0
            neighbor_diversities.append({
                "neighbor_idx": int(neighbor_idx),
                "neighbor_text": texts[neighbor_idx][:100],
                "jaccard_similarity": float(jaccard)
            })

    return {
        "query_idx": int(query_idx),
        "is_image_query": is_image_query,
        "neighbors": neighbor_diversities
    }


def create_image_to_text_visualization(
    model_type: str,
    sample_data: List[Dict],
    output_path: Path,
    n_neighbors: int = 5
) -> None:
    """
    创建Image-to-Text最近邻可视化图。

    Args:
        model_type: 模型类型
        sample_data: 包含query图像路径和最近邻文本的数据
        output_path: 输出图片路径
        n_neighbors: 最近邻数量
    """
    n_samples = len(sample_data)
    fig_height = 3 * n_samples
    fig, axes = plt.subplots(n_samples, 1, figsize=(14, fig_height))
    if n_samples == 1:
        axes = [axes]

    plt.rcParams['font.size'] = 9
    plt.rcParams['axes.titlesize'] = 11

    for idx, data in enumerate(sample_data):
        ax = axes[idx]
        ax.axis('off')

        # 左侧：查询图像
        ax_img = fig.add_axes([0.02, 1 - (idx + 1) * 0.9 / n_samples + 0.02,
                              0.12, 0.85 / n_samples])
        img = Image.open(data['query_image_path'])
        ax_img.imshow(img)
        ax_img.axis('off')

        # 右侧：最近邻文本列表
        ax_text = fig.add_axes([0.16, 1 - (idx + 1) * 0.9 / n_samples + 0.02,
                                0.82, 0.85 / n_samples])
        ax_text.axis('off')

        # Query图像标题
        ax_text.text(0.01, 0.95, f"Query Image (top-{n_neighbors} nearest texts)",
                     fontsize=10, fontweight='bold', transform=ax_text.transAxes)

        y_pos = 0.82
        line_height = 0.14

        for nn_idx, nn_data in enumerate(data['nearest_texts'][:n_neighbors], 1):
            text = nn_data['text']
            sim = nn_data['similarity']
            color = '#1f77b4' if nn_idx == 1 else '#7f7f7f'

            nn_text = f"{nn_idx}. [sim={sim:.3f}] {text[:80]}..."
            ax_text.text(0.01, y_pos, nn_text, fontsize=9, color=color,
                         transform=ax_text.transAxes, wrap=True)
            y_pos -= line_height

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    logger.info(f"Image-to-text visualization saved to {output_path}")


def create_text_to_image_visualization(
    model_type: str,
    sample_data: List[Dict],
    output_path: Path,
    n_neighbors: int = 5
) -> None:
    """
    创建Text-to-Image最近邻可视化图。

    Args:
        model_type: 模型类型
        sample_data: 包含query文本和最近邻图像路径的数据
        output_path: 输出图片路径
        n_neighbors: 最近邻数量
    """
    n_samples = len(sample_data)
    fig_height = 3.5 * n_samples
    fig, axes = plt.subplots(n_samples, 1, figsize=(14, fig_height))
    if n_samples == 1:
        axes = [axes]

    plt.rcParams['font.size'] = 9
    plt.rcParams['axes.titlesize'] = 11

    for idx, data in enumerate(sample_data):
        ax = axes[idx]
        ax.axis('off')

        # 顶部：Query文本
        ax_query = fig.add_axes([0.02, 1 - (idx + 1) * 0.9 / n_samples + 0.02,
                                 0.96, 0.25 / n_samples])
        ax_query.axis('off')
        query_text = f"Query Text: {data['query_text'][:100]}..."
        ax_query.text(0.01, 0.5, query_text, fontsize=10, fontweight='bold',
                     transform=ax_query.transAxes, wrap=True)

        # 底部：最近邻图像网格
        nn_start_y = 1 - (idx + 1) * 0.9 / n_samples + 0.02 + 0.25 / n_samples + 0.02
        img_width = 0.96 / n_neighbors
        img_height = 0.6 / n_samples

        for nn_idx, nn_data in enumerate(data['nearest_images'][:n_neighbors]):
            img_path = nn_data['image_path']
            sim = nn_data['similarity']

            ax_nn = fig.add_axes([0.02 + nn_idx * img_width,
                                   nn_start_y,
                                   img_width * 0.9,
                                   img_height])
            try:
                img = Image.open(img_path)
                ax_nn.imshow(img)
            except Exception:
                ax_nn.text(0.5, 0.5, 'Image not found',
                          ha='center', va='center', transform=ax_nn.transAxes)
            ax_nn.axis('off')
            ax_nn.set_title(f"NN{nn_idx+1} [sim={sim:.3f}]",
                            fontsize=8, pad=2)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    logger.info(f"Text-to-image visualization saved to {output_path}")


def run_nn_analysis(
    model_type: str = "clip",
    sample_size: int = 100,
    n_neighbors: int = 10
) -> Dict:
    """
    Run full nearest neighbor analysis.

    Args:
        model_type: Model to analyze
        sample_size: Number of samples to analyze
        n_neighbors: Number of nearest neighbors to find
    """
    # Load annotations
    annotations = load_coco_annotations()
    id_to_captions = get_image_id_to_captions(annotations)
    id_to_filename = get_image_id_to_filename(annotations)

    # Get image IDs
    image_ids = list(id_to_captions.keys())[:sample_size]

    # Build data
    image_paths = [config.VAL2017_DIR / id_to_filename[img_id] for img_id in image_ids]
    texts = [id_to_captions[img_id][0] for img_id in image_ids]

    # Filter valid
    valid_data = [(p, t) for p, t in zip(image_paths, texts) if p.exists()]
    image_paths = [v[0] for v in valid_data]
    texts = [v[1] for v in valid_data]

    logger.info(f"Running NN analysis for {len(image_paths)} samples with {model_type}")

    # Load model and extract embeddings
    model, processor, model_name = load_model_for_nn(model_type)
    image_embs, text_embs = extract_embeddings_nn(model, processor, model_name,
                                                    image_paths, texts)

    # Compute cross-modal similarity matrix
    sim_matrix = np.dot(image_embs, text_embs.T)

    results = {
        "model_type": model_type,
        "sample_size": len(image_paths),
        "n_neighbors": n_neighbors,
        "image_to_text_analysis": [],
        "text_to_image_analysis": [],
        "hard_negative_examples": []
    }

    # Analyze image-to-text retrieval (given image, find texts)
    attribute_words = ['red', 'blue', 'green', 'white', 'black', 'small', 'big',
                       'large', 'little', 'tall', 'short', 'young', 'old']

    logger.info("Analyzing image-to-text nearest neighbors...")
    for i in range(min(20, len(image_paths))):  # Analyze first 20
        nearest = find_nearest_texts_to_image(i, image_embs, text_embs, texts, k=n_neighbors)
        obj_analysis = analyze_main_object_bias(nearest, texts[i] if i < len(texts) else "")
        attr_analysis = analyze_attribute_neglect(nearest, attribute_words)

        results["image_to_text_analysis"].append({
            "query_image_idx": i,
            "nearest_texts": [{"idx": idx, "text": txt[:100], "sim": float(sim)}
                              for idx, txt, sim in nearest],
            "object_analysis": obj_analysis,
            "attribute_analysis": attr_analysis
        })

    # Analyze text-to-image retrieval (given text, find images)
    logger.info("Analyzing text-to-image nearest neighbors...")
    for i in range(min(20, len(texts))):  # Analyze first 20
        nearest = find_nearest_images_to_text(i, image_embs, text_embs, image_paths, k=n_neighbors)
        obj_analysis = analyze_main_object_bias(
            [(idx, texts[idx] if idx < len(texts) else "", 0) for idx, _, _ in nearest],
            texts[i]
        )

        results["text_to_image_analysis"].append({
            "query_text_idx": i,
            "query_text": texts[i][:100],
            "nearest_images": [{"idx": idx, "sim": float(sim)} for idx, _, sim in nearest],
            "object_analysis": obj_analysis
        })

    # Hard negative analysis
    logger.info("Analyzing hard negatives...")
    for i in range(min(10, len(image_paths))):
        # Image query
        all_embs_for_img = np.vstack([image_embs, text_embs])
        img_hard_neg = analyze_hard_negatives(i, True, all_embs_for_img, texts, k=5)

        # Text query
        txt_hard_neg = analyze_hard_negatives(i, False, all_embs_for_img, texts, k=5)

        results["hard_negative_examples"].append({
            "image_query_result": img_hard_neg,
            "text_query_result": txt_hard_neg
        })

    return results, image_paths, texts


def main():
    """Run NN analysis for all models."""
    results = {}
    vis_data = {}  # Store data for visualization

    for model_type in ["clip", "blip_itm", "blip2_itm"]:
        logger.info(f"\n{'='*60}")
        logger.info(f"Running NN analysis for {model_type}...")
        logger.info(f"{'='*60}")

        try:
            result, image_paths, texts = run_nn_analysis(model_type, sample_size=200, n_neighbors=10)
            results[model_type] = result

            # Prepare visualization data for this model
            img_to_text_samples = []
            for item in result["image_to_text_analysis"][:3]:
                img_idx = item["query_image_idx"]
                nn_texts = []
                for nn in item["nearest_texts"][:5]:
                    nn_texts.append({
                        "text": nn["text"],
                        "similarity": nn["sim"]
                    })
                img_to_text_samples.append({
                    "query_image_path": str(image_paths[img_idx]),
                    "nearest_texts": nn_texts
                })

            txt_to_img_samples = []
            for item in result["text_to_image_analysis"][:3]:
                txt_idx = item["query_text_idx"]
                nn_imgs = []
                for nn in item["nearest_images"][:5]:
                    nn_imgs.append({
                        "image_path": str(image_paths[nn["idx"]]),
                        "similarity": nn["sim"]
                    })
                txt_to_img_samples.append({
                    "query_text": item["query_text"],
                    "nearest_images": nn_imgs
                })

            vis_data[model_type] = {
                "img_to_text": img_to_text_samples,
                "txt_to_img": txt_to_img_samples
            }

        except Exception as e:
            logger.error(f"Error in NN analysis for {model_type}: {e}")
            results[model_type] = None
            vis_data[model_type] = None

    # Save results
    output_file = config.RESULTS_DIR / "nearest_neighbor_results.json"

    # Convert numpy types to Python native types for JSON serialization
    def convert_to_serializable(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_serializable(item) for item in obj]
        else:
            return obj

    serializable_results = convert_to_serializable(results)

    with open(output_file, 'w') as f:
        json.dump(serializable_results, f, indent=2)
    logger.info(f"\nResults saved to {output_file}")

    # Generate visualizations for each model
    logger.info("\nGenerating visualizations...")
    for model_type, data in vis_data.items():
        if data is None:
            continue

        # Image-to-text visualization
        img_to_text_path = config.RESULTS_DIR / f"nn_image_to_text_{model_type}.png"
        create_image_to_text_visualization(
            model_type, data["img_to_text"], img_to_text_path, n_neighbors=5
        )

        # Text-to-image visualization
        txt_to_img_path = config.RESULTS_DIR / f"nn_text_to_image_{model_type}.png"
        create_text_to_image_visualization(
            model_type, data["txt_to_img"], txt_to_img_path, n_neighbors=5
        )

    logger.info("\nAll visualizations saved!")

    return results


if __name__ == "__main__":
    main()
