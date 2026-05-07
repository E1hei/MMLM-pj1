"""
Task 2 (Extension): BLIP vs BLIP-2 Captioning Case Comparison

展示BLIP和BLIP-2在同一批图片上的caption生成对比案例，
生成可视化对比图到results/目录。

功能：
- 选择若干张有代表性的COCO图片
- 分别用BLIP和BLIP-2生成caption
- 将结果与ground-truth captions进行对比
- 生成并保存可视化对比图
"""

import os
import sys
import json
import torch
import numpy as np
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import config
from scripts.py.utils import (
    setup_logger, load_coco_annotations,
    get_image_id_to_captions, get_image_id_to_filename, batch_items
)


logger = setup_logger("captioning_comparison")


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


def generate_caption_single(
    model, processor, image_path: Path, max_length: int = 50
) -> str:
    """Generate caption for a single image."""
    from PIL import Image

    image = Image.open(image_path).convert("RGB")

    with torch.no_grad():
        inputs = processor(images=image, return_tensors="pt")
        inputs = {k: v.cuda() for k, v in inputs.items()}
        generated = model.generate(
            pixel_values=inputs["pixel_values"],
            max_length=max_length,
            num_beams=5,
        )
        generated_text = processor.decode(generated[0], skip_special_tokens=True)

    return generated_text


def select_diverse_samples(
    id_to_captions: Dict[int, List[str]],
    id_to_filename: Dict[int, str],
    num_samples: int = 8
) -> List[Tuple[Path, List[str], int]]:
    """
    选择多样化的样本，覆盖不同场景类型。

    选择策略：
    - 选择有不同主体物的图片（人、动物、物体、场景等）
    - 选择caption长度不同的图片
    """
    import random

    valid_items = []
    for img_id, captions in id_to_captions.items():
        filename = id_to_filename.get(img_id)
        if filename:
            img_path = config.VAL2017_DIR / filename
            if img_path.exists():
                valid_items.append((img_path, captions, img_id))

    if len(valid_items) <= num_samples:
        return valid_items

    # 按caption内容简单分类，选择不同类型的样本
    selected = []
    remaining = valid_items.copy()

    # 优先选择caption包含人物的图片
    person_caps = [(p, c, i) for p, c, i in remaining
                   if any('person' in cap.lower() or 'man' in cap.lower() or
                          'woman' in cap.lower() or 'child' in cap.lower()
                          for cap in c)]
    if person_caps:
        selected.append(random.choice(person_caps))
        remaining = [r for r in remaining if r not in selected]

    # 选择包含动物的图片
    animal_caps = [(p, c, i) for p, c, i in remaining
                   if any('dog' in cap.lower() or 'cat' in cap.lower() or
                          'bird' in cap.lower() or 'horse' in cap.lower()
                          for cap in c)]
    if animal_caps:
        selected.append(random.choice(animal_caps))
        remaining = [r for r in remaining if r not in selected]

    # 选择包含食物的图片
    food_caps = [(p, c, i) for p, c, i in remaining
                 if any('pizza' in cap.lower() or 'food' in cap.lower() or
                        'cake' in cap.lower() or 'apple' in cap.lower()
                        for cap in c)]
    if food_caps:
        selected.append(random.choice(food_caps))
        remaining = [r for r in remaining if r not in selected]

    # 选择包含车辆的图片
    vehicle_caps = [(p, c, i) for p, c, i in remaining
                    if any('car' in cap.lower() or 'bus' in cap.lower() or
                           'bike' in cap.lower() or 'motorcycle' in cap.lower()
                           for cap in c)]
    if vehicle_caps:
        selected.append(random.choice(vehicle_caps))
        remaining = [r for r in remaining if r not in selected]

    # 随机填充剩余位置
    while len(selected) < num_samples and remaining:
        item = random.choice(remaining)
        if item not in selected:
            selected.append(item)
        remaining.remove(item)

    return selected


def create_comparison_figure(
    samples: List[Tuple[Path, List[str], int, str, str]],
    output_path: Path
) -> None:
    """
    创建BLIP vs BLIP-2 captioning对比可视化图。

    Args:
        samples: List of (image_path, ground_truth_captions, image_id, blip_caption, blip2_caption)
        output_path: 输出图片路径
    """
    num_samples = len(samples)
    fig_width = 16
    fig_height = 3 * num_samples  # 每行显示一张图片的信息

    fig, axes = plt.subplots(num_samples, 1, figsize=(fig_width, fig_height))
    if num_samples == 1:
        axes = [axes]

    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.titlesize'] = 12
    plt.rcParams['axes.labelsize'] = 10

    for idx, (img_path, gt_captions, img_id, blip_cap, blip2_cap) in enumerate(samples):
        ax = axes[idx]

        # 左边显示图片
        ax_img = fig.add_axes([0.02, 1 - (idx + 1) * 0.9 / num_samples + 0.02,
                              0.18, 0.85 / num_samples])
        img = Image.open(img_path)
        ax_img.imshow(img)
        ax_img.axis('off')

        # 右边显示caption对比
        ax_text = fig.add_axes([0.22, 1 - (idx + 1) * 0.9 / num_samples + 0.02,
                                0.76, 0.85 / num_samples])
        ax_text.axis('off')

        # 构建对比文本
        y_pos = 0.95
        line_height = 0.12

        # Ground Truth captions
        ax_text.text(0.02, y_pos, 'Ground Truth:', fontsize=10, fontweight='bold',
                     transform=ax_text.transAxes, color='#2E86AB')
        y_pos -= line_height
        for i, cap in enumerate(gt_captions[:3], 1):  # 最多显示3条
            cap_text = f"  {i}. {cap}"
            ax_text.text(0.02, y_pos, cap_text, fontsize=9, fontfamily='sans-serif',
                         transform=ax_text.transAxes, wrap=True)
            y_pos -= line_height

        y_pos -= 0.05

        # BLIP caption
        ax_text.text(0.02, y_pos, 'BLIP:', fontsize=10, fontweight='bold',
                     transform=ax_text.transAxes, color='#A23B72')
        y_pos -= line_height
        ax_text.text(0.02, y_pos, f'  {blip_cap}', fontsize=9, fontfamily='sans-serif',
                     transform=ax_text.transAxes, style='italic')
        y_pos -= line_height + 0.05

        # BLIP-2 caption
        ax_text.text(0.02, y_pos, 'BLIP-2:', fontsize=10, fontweight='bold',
                     transform=ax_text.transAxes, color='#F18F01')
        y_pos -= line_height
        ax_text.text(0.02, y_pos, f'  {blip2_cap}', fontsize=9, fontfamily='sans-serif',
                     transform=ax_text.transAxes, style='italic')

        # 添加分隔线
        ax_text.plot([0, 1], [y_pos - 0.05, y_pos - 0.05], color='gray',
                     linestyle='-', linewidth=0.5, transform=ax_text.transAxes)

        # 隐藏原axes
        ax.axis('off')

    plt.tight_layout()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()

    logger.info(f"Comparison figure saved to {output_path}")


def create_detailed_comparison_json(
    samples: List[Tuple[Path, List[str], int, str, str]],
    output_path: Path
) -> None:
    """
    创建详细的JSON对比结果文件。
    """
    results = []
    for img_path, gt_captions, img_id, blip_cap, blip2_cap in samples:
        results.append({
            "image_id": img_id,
            "image_path": str(img_path),
            "ground_truth_captions": gt_captions,
            "blip_caption": blip_cap,
            "blip2_caption": blip2_cap,
        })

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    logger.info(f"Detailed comparison JSON saved to {output_path}")


def run_comparison(num_samples: int = 8) -> None:
    """
    运行BLIP vs BLIP-2 captioning对比。

    Args:
        num_samples: 选择的样本数量
    """
    logger.info("=" * 60)
    logger.info("BLIP vs BLIP-2 Captioning Case Comparison")
    logger.info("=" * 60)

    # 加载annotations
    annotations = load_coco_annotations()
    id_to_captions = get_image_id_to_captions(annotations)
    id_to_filename = get_image_id_to_filename(annotations)

    # 选择样本
    logger.info(f"Selecting {num_samples} diverse samples...")
    samples = select_diverse_samples(id_to_captions, id_to_filename, num_samples)

    if not samples:
        raise RuntimeError("No valid samples found")

    logger.info(f"Selected {len(samples)} samples for comparison")

    # 加载模型
    blip_model, blip_processor = load_blip_caption_model()
    blip2_model, blip2_processor = load_blip2_caption_model()

    # 生成captions
    comparison_data = []

    logger.info("Generating captions...")
    for img_path, gt_captions, img_id in samples:
        logger.info(f"Processing image {img_id}: {img_path.name}")

        # BLIP caption
        blip_caption = generate_caption_single(blip_model, blip_processor, img_path)
        logger.info(f"  BLIP: {blip_caption}")

        # BLIP-2 caption
        blip2_caption = generate_caption_single(blip2_model, blip2_processor, img_path)
        logger.info(f"  BLIP-2: {blip2_caption}")

        comparison_data.append((img_path, gt_captions, img_id, blip_caption, blip2_caption))

    # 释放模型内存
    del blip_model, blip_processor, blip2_model, blip2_processor
    torch.cuda.empty_cache()

    # 生成可视化图
    figure_path = config.RESULTS_DIR / "blip_vs_blip2_captioning_comparison.png"
    create_comparison_figure(comparison_data, figure_path)

    # 生成详细JSON
    json_path = config.RESULTS_DIR / "blip_vs_blip2_captioning_comparison.json"
    create_detailed_comparison_json(comparison_data, json_path)

    logger.info("=" * 60)
    logger.info("Comparison complete!")
    logger.info(f"Results saved to:")
    logger.info(f"  - Figure: {figure_path}")
    logger.info(f"  - JSON: {json_path}")
    logger.info("=" * 60)

    return comparison_data


def main():
    """主函数：运行captioning案例对比"""
    import argparse

    parser = argparse.ArgumentParser(
        description='BLIP vs BLIP-2 Captioning Case Comparison'
    )
    parser.add_argument(
        '--num-samples', type=int, default=8,
        help='Number of samples to compare (default: 8)'
    )

    args = parser.parse_args()

    run_comparison(num_samples=args.num_samples)


if __name__ == "__main__":
    main()
